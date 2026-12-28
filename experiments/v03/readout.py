"""Matched observations at fixed learned settings; continuous stream within each split."""
from replicate import *

def study(job):
    i,task=job
    par=chosen(task,'random' if task=='xor' else 'de')
    R=[];Y=[]
    for j in range(3):
        u,y=dataset(task,i,j)
        q,s=stream(2,u,par,i,j,raw=True)
        assert not s[0]
        noise=np.random.default_rng(408000+i*10+j).normal(size=q[:,:,:,:,:3].shape)
        obs=q[:,:,:,:,:3]+.0005*noise
        z=obs[:,-1,-1]
        h=features(z)
        # Compare linear coordinate sensing with nonlinear optical postprocessing.
        v=np.sort(z,axis=1)
        R.append(dict(center=h[:,:3],xyz=z.reshape(len(y),6),
                      pair_signed=np.c_[h[:,:3],z[:,1]-z[:,0]],
                      pair_abs=np.c_[h[:,:3],np.abs(z[:,1]-z[:,0])],
                      shape=h,previous=features(obs[:,-1,-2]),
                      blur=features(q[:,-1,:,:,:3].mean(1)+.0005*noise[:,-1,-1]),
                      height=obs[:,:,-1,:,2].mean(2),
                      two_times=np.concatenate([features(obs[:,k,-1]) for k in [-2,-1]],1)))
        Y.append(y)
    rows=[]
    for key in R[0]:
        X=[z[key] for z in R]
        v,w=fit(task,X,Y)
        pred=predict(w,X[2])
        rows.append(dict(seed=i,task=task,key=key,dim=X[0].shape[1],test=loss(task,pred,Y[2])))
    return rows

def generalize(i):
    par=chosen('xor','random')
    rows=[];X=[];Y=[]
    for j in range(3):
        u,y=dataset('xor',i,j)
        z,s=stream(2,u,par,i,j)
        assert not s[0]
        X.append(features(z));Y.append(y)
    m=fit('xor',X,Y)[1]
    for a in (.15,.3,.45,.6,.8,.95,0.):
        Z=[];T=[]
        for j in range(3):
            rng=np.random.default_rng(803000+10*i+j)
            u=rng.uniform(-1,1,(len(Y[j]),2))
            if a:u=np.sign(u)*a+rng.normal(0,.025,u.shape)
            u=np.clip(u,-1,1)
            y=(u[:,0]*u[:,1]<0).astype(int)
            q,s=stream(2,u,par,i,j)
            if s[0]:break
            Z.append(features(q));T.append(y)
        if s[0]:
            rows.append(dict(seed=i,amplitude=a,status=int(s[0]),frozen=1.,refit=1.))
            continue
        w=fit('xor',Z,T)[1]
        def err(net):return loss('xor',predict(net,Z[2]),T[2])
        rows.append(dict(seed=i,amplitude=a,status=0,frozen=err(m),refit=err(w)))
    return rows
if __name__=='__main__':
    jobs('observe',[(i,t) for i in range(1000,1030) for t in ('xor','rings')],study)
    jobs('generalize',list(range(1000,1030)),generalize)

