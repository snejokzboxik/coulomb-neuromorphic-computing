from memory import *
from sklearn.datasets import make_moons,make_circles,make_blobs
from scipy.stats import qmc
from sklearn.neural_network import MLPClassifier,MLPRegressor
from sklearn.linear_model import Ridge
def generate(task,n,seed):
    rng=np.random.default_rng(seed)
    x=rng.uniform(-1,1,(n,2))
    if task in ['AND','OR','XOR']:
        b=x>0
        return np.sign(x)*.8+rng.normal(0,.04,x.shape),{'AND':np.all(b,1),'OR':np.any(b,1),'XOR':b[:,0]!=b[:,1]}[task].astype(int)
    if task=='moons':
        a,y=make_moons(n,noise=.12,random_state=seed);return (a-[.5,.25])*.65,y
    if task=='rings':return make_circles(n,noise=.055,factor=.4,random_state=seed)
    if task=='spirals':
        y=rng.integers(0,2,n);r=rng.uniform(.15,1,n)
        a=r*1.7*pi+y*pi
        return np.c_[r*np.sin(a),r*np.cos(a)]+rng.normal(0,.035,x.shape),y
    if task=='sectors':return x,((np.arctan2(x[:,1],x[:,0])+pi)*3/pi).astype(int)%3
    return x,np.sin(3*x[:,0])*np.cos(2*x[:,1])+.2*x[:,0]**2
def apply(par):
    A,dc,gx,gz=par
    p=particles(2);f=80.
    x=evolve(G,p,initial(2,center(G,p,dc)),drive(250,A,f,dc),f,48)[0][-1]
    if not np.isfinite(x).all():return None
    Z=[]
    for u,v in ALL:
        S=drive(4,A,f,dc)
        S[:,3]+=gx*u
        S[:,2]+=gz*v
        y,s=evolve(G,p,x,S,f,48)
        if s[0]:return None
        Z.append(y[-1,:,:3].ravel())
    return np.array(Z)
tasks=['AND','OR','XOR','moons','rings','spirals','sectors','regression']
pars=np.vstack(([2500,260,5,8],qmc.scale(qmc.LatinHypercube(4,seed=817).random(14),[2050,235,2,3],[3650,275,12,17])))
def run(seed):
    global ALL
    raw=[generate(t,n,9000+seed*10+j) for t in tasks for j,n in enumerate([250,150,300])]
    ALL=np.vstack([x for x,y in raw]);labels=np.concatenate([y for x,y in raw])
    with ThreadPoolExecutor(6) as pool:results=list(pool.map(apply,pars))
    X=np.stack([z if z is not None else np.full((len(ALL),6),np.nan) for z in results])
    np.savez_compressed(out/f'fit{seed}.npz',settings=pars,inputs=ALL,labels=labels,states=X.astype('f'))
    rows=[]
    for i,t in enumerate(tasks):
        sel=slice(i*700,(i+1)*700)
        y=labels[sel];xx=ALL[sel];reg=t=='regression'
        Y=y[:,None] if reg else np.eye(int(y.max())+1)[y.astype(int)]
        def metric(p,b):
            return np.sqrt(np.mean((p[:,0]-b)**2))/b.std() if reg else 1-(p.argmax(1)==b).mean()
        def split(h):return [h[:250],h[250:400],h[400:]]
        def evaluate(z):
            if not np.isfinite(z).all():return np.inf,np.inf
            p,v,_=predict(split(z),split(Y))
            return metric(v,y[250:400]),metric(p,y[400:])
        L=np.array([evaluate(z[sel]) for z in X])
        best=np.argmin(L[:,0])
        for j,(va,te) in enumerate(L):rows.append([t,seed,'field',j,va,te,int(j==best)])
        poly=np.c_[xx,xx**2,xx.prod(1),np.ones(len(xx))]
        for name,z in [('linear',xx),('poly',poly)]:
            rows.append([t,seed,name,-1,*evaluate(z),0])
        model=(MLPRegressor if reg else MLPClassifier)(hidden_layer_sizes=(8,),solver='lbfgs',max_iter=400,random_state=seed)
        model.fit(xx[:250],y[:250])
        def ml(z,b):
            p=model.predict(z)
            return np.sqrt(np.mean((p-b)**2))/b.std() if reg else np.mean(p!=b)
        rows.append([t,seed,'mlp',-1,ml(xx[250:400],y[250:400]),ml(xx[400:],y[400:]),0])
    return rows
if __name__=='__main__':
    with open(out/'training.csv','w',newline='') as fp:
        w=csv.writer(fp);w.writerow('task seed model setting val_error test_error selected'.split())
        for i in range(5):w.writerows(run(i));fp.flush()

