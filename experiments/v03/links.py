"""Local accessibility of the time-averaged pair coefficients k Q_i Q_j / r^3."""
from pnn03_core import *
def check(job):
    n,i=job
    p=particles(n)
    x=initial(n,center(G,p,260),i)
    idx=np.triu_indices(n,1)
    def coeff(theta):
        a,f,d=np.array([2500.,80.,260.])*(1+theta)
        y,s=evolve(G,p,x,drive(260,a,f,d),f,96,samples=8)
        if s[0]:raise RuntimeError(s)
        q=y[-80:,:,:3]
        r=np.linalg.norm(q[:,idx[0]]-q[:,idx[1]],axis=-1)*.001
        return (K*p[0,1]**2/r**3).mean(0),np.max(np.linalg.norm(y[-1,:,:3]-y[-9,:,:3],axis=1))
    base,rest=coeff(np.zeros(3))
    rows=[];previous=None
    for eps in (.001,.0005,.00025):
        cols=[];res=rest
        for step in np.eye(3)*eps:
            a,s=coeff(step);b,t=coeff(-step)
            cols.append((a-b)/base/(2*eps));res=max(res,s,t)
        M=np.stack(cols,axis=1)
        sv=np.linalg.svd(M,compute_uv=False)
        change=np.linalg.norm(M-previous)/max(np.linalg.norm(M),1.e-15) if previous is not None else -1.
        previous=M
        w=np.pad(sv,(0,3-len(sv)))
        rows.append(dict(N=n,seed=i,eps=eps,edges=len(base),residual_mm=res,
                         s1=w[0],s2=w[1],s3=w[2],rank=int(sum(sv>sv[0]*1.e-3)),rel_change=change))
    return rows
if __name__=='__main__':
    jobs('links',[(n,i) for n in (2,4,8) for i in range(1700,1720)],check)

