"""PNN with uninterrupted streams within each split. No copied inter-example state."""
from base import *
from train import generate
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPClassifier,MLPRegressor
import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore',category=ConvergenceWarning)

# RF peak, frequency, cap, RF gain, cap gain, cycles, pattern
base=(2500.,80.,260.,125.,8.,6,0)
def banks():
    rng=np.random.default_rng(281)
    groups={k:[base] for k in ('gain','field','time','joint')}
    for i,(a,f,d,L,m) in enumerate([(2200,70,235,3,1),(2650,90,250,4,2),
            (3000,70,265,8,3),(2050,60,245,6,4),(3100,80,260,5,5)]):
        g,b=[(300,22),(90,28),(380,10),(210,30),(400,30)][i]
        groups['gain'].append((2500,80,260,g,b,6,0))
        groups['field'].append((a,f,d,125,8,6,0))
        groups['time'].append((2500,80,260,125,8,L,m))
        groups['joint'].append((a,f,d,g,b,L,m))
    return groups

def dataset(task,i,j,length=None):
    size=length or [CFG['train'],CFG['valid'],CFG['test']][j]
    seed=400000+100*i+j
    rng=np.random.default_rng(seed)
    if task=='wave':
        # Chronological 12 points of one square or sine wave, random circular shift.
        y=rng.integers(2,size=size)
        t=rng.integers(12,size=size)[:,None]+np.arange(12)
        v=np.sin(2*np.pi*(t+.5)/12)
        return np.where(y[:,None]==0,v,np.sign(v))*.88+rng.uniform(-.08,.08,v.shape),y
    X,y=generate('XOR' if task=='xor' else task,size,seed)
    return np.clip(X/(1.5 if task=='moons' else 1.3),-1,1),y

def command(U,par):
    a,f,d,g,b,L,m=par
    if U.shape[1]==12:
        L=12
        x=y=U
    else:
        x,y=[np.broadcast_to(v[:,None],(len(U),L)) for v in U.T]
    t=np.arange(L)
    first=t<(L+1)//2
    if m==1:x,y=x*first,y*(~first)
    if m==2:x,y=x*(~first),y*first
    if m==3:x,y=x*np.where(first,1,-1),y
    if m==4:x,y=x,y*np.where(t%2,1,-1)
    if m==5:x,y=np.where(first,x,y),np.where(first,y,-x) if U.shape[1]==2 else -y
    return (a+g*x).astype(float),(d+b*y).astype(float)

def stream(n,U,par,i,j,steps=48,wash=0,temp=296.,sigma=.5,variant='',factor=0.,raw=False,drag=1,coupling=1.,device=None):
    a,f,d,g,b,L,m=par
    rng=np.random.default_rng(1000000+100*i+j if device is None else device)
    diam=40*np.ones(n)
    ne=80000*np.ones(n)
    if variant=='diam':
        diam*=1+factor*rng.normal(size=n)
        ne*=(diam/40)**2
    if variant=='charge':ne*=1+factor*rng.normal(size=n)
    p=particles(n,diam,ne)
    x=initial(n,center(G,p,d),1300000+100*i+j)
    A,D=command(U,par)
    L=A.shape[1]
    prep=CFG['prep']
    S=drive(prep+len(U)*(L+wash),a,f,d)
    block=S[prep:].reshape(len(U),L+wash,7)
    block[:,wash:,0]=A
    block[:,wash:,2]=D
    if variant=='jitter':
        S[:,0]*=1+factor*rng.normal(size=len(S))
    if variant=='dc_lag':S[1:,2]=S[:-1,2].copy()
    if variant=='phase':S[:,5]=rng.normal(size=len(S))*factor
    if variant=='freq':S[:,1]*=1+factor*rng.normal(size=len(S))
    if variant=='lag':S[1:,:]=S[:-1,:].copy()
    if variant=='tau':
        k=steps
        T=np.repeat(S,k,0)
        prev=a
        v=np.exp(-1000*(np.arange(k)+.5)/(f*k*factor))
        for idx,level in enumerate(S[:,0]):
            T[k*idx:k*(idx+1),0]=level+(prev-level)*v
            prev=level+(prev-level)*np.exp(-1000/(f*factor))
        S=T
        ref=f*k
        h=1
    else:ref,h=float(f),steps
    if S[:,0].min()<500 or S[:,0].max()>4000 or S[:,2].min()<100 or S[:,2].max()>300:
        raise ValueError('command outside bounds')
    samples=4 if raw and h>1 else 1
    y,st=evolve(G,p,x,S,ref,h,drag,0.,coupling,temp,1600000+100*i+j,0.,samples)
    if st[0]:return None,st
    if variant=='tau':y=y[k-1::k]
    if raw:return y[prep*samples:].reshape(len(U),L+wash,samples,n,6),st
    z=y[prep+L+wash-1::L+wash,:,:3]
    return z+np.random.default_rng(1800000+100*i+j).normal(size=z.shape)*sigma*.001,st

def features(z):
    c=z.mean(1)
    return np.c_[c,((z-c[:,None,:])**2).mean(1)]

def loss(task,pred,y):
    if task=='regression':
        return float(np.sqrt(np.mean((pred[:,0]-y)**2))/y.std())
    return float(np.mean(pred.argmax(1)!=y))

def fit(task,X,Y):
    T=Y[0][:,None] if task=='regression' else np.eye(10 if task=='digits' else 3 if task=='sectors' else 2)[Y[0].astype(int)]
    m=X[0].mean(0)
    sd=np.maximum(X[0].std(0),1e-9)
    z=[(x-m)/sd for x in X]
    avg=T.mean(0)
    W=np.stack([np.linalg.solve(z[0].T@z[0]+r*np.eye(len(m)),z[0].T@(T-avg)) for r in [1e-4,.01,1,10,100]])
    err=[loss(task,z[1]@w+avg,Y[1]) for w in W]
    k=int(np.argmin(err))
    return err[k],(m,sd,W[k],avg)
def predict(model,x):
    m,sd,w,avg=model
    return (x-m)/sd@w+avg

def trial(n,task,i,par,final=False,**kw):
    X=[];Y=[];minsep=100.;radius=0.
    for j in range(3 if final else 2):
        u,y=dataset(task,i,j)
        q,s=stream(n,u,par,i,j,**kw)
        if q is None:return dict(status=int(s[0]),split=j,val=-1.,test=-1.,sep=s[2],radius=s[4])
        minsep=min(minsep,s[2]);radius=max(radius,s[4])
        X.append(features(q));Y.append(y)
    v,model=fit(task,X,Y)
    return dict(status=0,split=-1,val=v,test=loss(task,predict(model,X[-1]),Y[-1]) if final else -1.,
                sep=minsep if n>1 else -1.,radius=radius)

