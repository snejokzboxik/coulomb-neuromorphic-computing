"""Robust search over device distributions with the same three-snapshot readout."""
from replicate import *

def candidates():
    pool=[chosen('xor','random'),chosen('xor','gp'),chosen('xor','de'),choices['xor']]
    for a,f,d,g,b in qmc.scale(qmc.LatinHypercube(5,seed=601).random(20),
                              [1800,54,225,100,10],[2500,78,260,420,38]):
        pool.append((a,f,d,g,b,6,4))
    return pool

def evaluate(job):
    index,i,kind,v,final=job
    par=candidates()[index]
    rows=[]
    X=[];Y=[]
    for j in range(3 if final else 2):
        u,y=dataset('xor',i,j)
        q,s=stream(2,u,par,i,j,raw=True,variant=kind,factor=v,device=4700000+i)
        if s[0]:break
        z=q[:,-3:,-1,:,:3]+np.random.default_rng(510000+10*i+j).normal(size=(len(u),3,2,3))*.0005
        H=features(z.reshape(-1,2,3)).reshape(len(y),18)
        X.append(H);Y.append(y)
    for size in (6,18):
        te=-1.
        if s[0]:val=1.;te=1. if final else -1.
        else:
            Z=[x[:,-size:] for x in X]
            val,m=fit('xor',Z,Y)
            if final:te=loss('xor',predict(m,Z[2]),Y[2])
        rows.append(dict(index=index,seed=i,kind=kind,sigma=v,size=size,status=int(s[0]),val=val,test=te,
                         A=par[0],f=par[1],dc=par[2],g=par[3],b=par[4]))
    return rows
if __name__=='__main__':
    r=jobs('device_search',[(k,i,kind,v,False) for k in range(24) for i in range(1500,1504)
                             for kind in ('charge','diam') for v in (.01,.05)],evaluate)
    best=min(range(24),key=lambda k:np.mean([x['val'] for x in r if x['index']==k and x['size']==18]))
    print('device selection',best)
    jobs('device_test',[(k,i,kind,v,True) for k in sorted({0,best}) for i in range(1600,1630)
                         for kind,v in [('charge',0),('charge',.01),('charge',.05),('diam',.01),('diam',.05)]],evaluate)

