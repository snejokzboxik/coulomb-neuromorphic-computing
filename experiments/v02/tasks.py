from memory import *
from scipy.integrate import solve_ivp
from sklearn.metrics import roc_auc_score,average_precision_score
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
def data(kind,seed,n):
    rng=np.random.default_rng(45273+seed)
    if kind=='channel':
        s=rng.choice([-3.,-1,1,3],size=n+15)
        t=np.arange(n)+9
        z=sum(c*s[t+j] for j,c in zip(range(2,-8,-1),[.08,-.12,1.,.18,-.1,.091,-.05,.04,.03,.01]))
        return (z+.036*z**2-.011*z**3+rng.normal(0,.07,n))/6,s[t],None
    if kind=='wave':
        b=rng.integers(2,size=n//20+1)
        phase=rng.uniform(0,2*pi,len(b))
        j=np.arange(n)//20
        x=np.sin(2*pi*np.arange(n)/10+phase[j])
        return np.where(b[j],2/pi*np.arcsin(x),x)+rng.normal(0,.035,n),b[j],None
    if kind=='MG' or kind=='anomaly':
        dt=.1;z=np.empty(170+10000+10*n+20)
        z[:171]=rng.uniform(.6,1.4)
        for j in range(170,len(z)-1):
            a=z[j-170];z[j+1]=z[j]+dt*(.2*a/(1+a**10)-.1*z[j])
        x=(z[-10*(n+1)::10]-1)*1.6
    else:
        def rhs(t,s):
            a,b,c=s
            if kind=='Lorenz':return [10*(b-a),a*(28-c)-b,a*b-8*c/3]
            return [-b-c,a+.2*b,.2+c*(a-5.7)]
        h=.04 if kind=='Lorenz' else .2
        t=50+h*np.arange(n+1)
        x=solve_ivp(rhs,[0,t[-1]+.1],rng.uniform(.2,2,3),method='DOP853',rtol=1e-8,atol=1e-10,t_eval=t).y[0]/(23 if kind=='Lorenz' else 13)
    labels=np.zeros(n)
    if kind=='anomaly' and seed%10==2:
        ix=rng.choice(np.arange(120,n-1),size=24,replace=False)
        labels[ix-1]=1
        x[ix]+=rng.choice([-.35,.35],len(ix))
    return x[:-1],x[1:],labels
def benchmark(job):
    kind,seed=job
    seq=[];Y=[];models={};rows=[]
    for j,n in enumerate(SIZES):
        u,y,labels=data(kind,seed*10+j,n+WASH)
        seq.append(u);Y.append(y[WASH:,None])
    for n in [1,2,8]:
        for i,u in enumerate(seq):
            y,s=response(G,particles(n),np.r_[np.zeros(100),u],mode='both')
            if s[0]:raise ArithmeticError((job,n,s))
            x=y[100+WASH:,:,:3].reshape(len(Y[i]),-1)
            models.setdefault('N'+str(n),[]).append(x)
            if n==8:models.setdefault('N8pca6',[]).append(x)
    for k in ('delay','linear','esn','poly'):models[k]=control(seq,k,6,seed)
    for k in ('delay','linear','esn'):models[k+'24']=control(seq,k,24,seed)
    for name,X in models.items():
        p,_,_=predict(X,Y,6 if name=='N8pca6' else None)
        p=p[:,0];t=Y[2][:,0]
        if kind=='channel':metric='SER';value=np.mean(np.clip(2*np.floor(p/2)+1,-3,3)!=t)
        elif kind=='wave':
            metric='accuracy'; value=np.mean((p.reshape(-1,20)[:,-1]>.5)==t[19::20])
        elif kind=='anomaly':
            metric='AUROC';value=roc_auc_score(labels[WASH:],abs(t-p))
            rows.append([kind,seed,name,'AUPRC',average_precision_score(labels[WASH:],abs(t-p))])
        else:
            metric='NRMSE';value=np.sqrt(np.mean((t-p)**2))/t.std()
        rows.append([kind,seed,name,metric,value])
    return rows
if __name__=='__main__':
    with ThreadPoolExecutor(5) as pool:res=list(pool.map(benchmark,[(k,i) for k in ['channel','wave','MG','Lorenz','Rossler','anomaly'] for i in range(5)]))
    with open(out/'tasks.csv','w',newline='') as fp:
        w=csv.writer(fp);w.writerow('task seed model metric score'.split())
        for r in res:w.writerows(r)



