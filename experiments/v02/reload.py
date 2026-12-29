from memory import *
from summary import write
from scipy.optimize import linear_sum_assignment
def job(par):
    n,seed,A,reset,temp,mode=par
    seq=aligned(seed);Y=[targets(u) for u in seq]
    D=[];natural=[];registered=[];invariant=[];com=[];tensor=[];spectral=[];previous=None
    for j,u in enumerate(seq):
        ic=100*seed+(j if reset=='new' else 0)
        y,s=response(G,particles(n),np.r_[np.zeros(100),u],steps=64,mode=mode,A=float(A),noise=temp,seed=ic,thermal_seed=400000+100*seed+j,start=previous if reset=='stream' else None)
        if s[0]:return [par+['reject',s[0]]+[np.nan]*7]
        previous=y[-1]
        pos=y[80:100,:,:3].mean(0)
        if j==0:ref=pos
        _,ix=linear_sum_assignment(np.linalg.norm(ref[:,None,:]-pos[None,:,:],axis=-1))
        D.append(np.sqrt(np.mean((ref-pos[ix])**2)))
        z=y[200:,:,:3]
        natural.append(z.reshape(len(z),-1))
        registered.append(z[:,ix].reshape(len(z),-1))
        com.append(z.mean(1))
        tensor.append(features(y[200:])['shape'])
        x=z-z.mean(axis=1,keepdims=True)
        i,k=np.triu_indices(n,1)
        dist=np.linalg.norm(x[:,i]-x[:,k],axis=2)
        invariant.append(np.sort(dist,axis=1))
        # fixed smooth radial basis of distances, centre of mass, shape eigenvalues
        spectral.append(np.c_[z.mean(1),np.linalg.eigvalsh(x.transpose(0,2,1)@x),np.stack([np.exp(-((dist-r)/.045)**2).mean(1) for r in np.linspace(.12,.95,18)],1)])
    return [par+[name,max(D)*1000,*score(predict(X,Y)[0],Y[-1])[:7]] for name,X in zip(['labels','match','sorted_dist','com','tensor','moments'],[natural,registered,invariant,com,tensor,spectral])]
if __name__=='__main__':
    jobs=[[n,i,A,k,t,m] for n,A in [(2,2500),(8,2500),(16,2500),(16,3750)] for i in range(31,36) for k,t in [('same',0.),('new',0.),('stream',0.),('stream',296.)] for m in ['both','quad']]
    with ThreadPoolExecutor(6) as pool:results=list(pool.map(job,jobs))
    write('reload','N seed peak init temp mode readout mismatch_um MC IPC2 XOR parity N2 N5 N10'.split(),sum(results,[]))

