from motion import *
from scipy.spatial.distance import pdist
def schedule(u,A=2500.,f=80.,dc=260.,mode='dip',gain=1.,bias=0.):
    S=drive(len(u),A,f,dc);S[:,3]+=bias
    if mode in ('dip','mix','both'):S[:,3]+=5*gain*u
    if mode in ('quad','mix'):S[:,0]+=A*.05*gain*u
    if mode in ('cap','both'):S[:,2]+=8*gain*u
    if mode=='fm':S[:,1]+=f*.025*gain*u
    if mode=='phase':S[:,5]=.06*gain*u
    if mode=='hom':S[:,6]=.5*gain*u
    if mode=='second':S[:,4]+=5*gain*u
    return S
def response(G,P,u,steps=48,seed=13,start=None,samples=1,flow=0.,noise=0.,drag=1,thermal_seed=None,**kwargs):
    S=schedule(u,**kwargs);f=kwargs.get('f',80.)
    if start is None:start=initial(len(P),center(G,P,S[0,2]),seed)
    return evolve(G,P,start,S,f,steps,drag,flow,1.,noise,seed if thermal_seed is None else thermal_seed,0.,samples)
def scales(X):
    x=X-X.mean(0)
    h=np.linalg.eigvalsh(x.T@x/len(x))
    return h.sum()**2/max(1e-50,h@h)
def features(y):
    x=y[:,:,:3];c=x.mean(1);r=x-c[:,None,:]
    s=np.stack([(r[:,:,i]*r[:,:,j]).mean(1) for i,j in [(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]],axis=1)
    width=np.sqrt(s[:,:3].sum(1))
    z=x[:,:,2]-1.74
    optical=np.exp(-((x[:,:,0]-.1)**2+z**2)/.25).mean(1)
    return dict(coords=x.reshape(len(x),-1),com=c,internal=r.reshape(len(x),-1),shape=s,
        velocity=y[:,:,3:].reshape(len(x),-1),width=width[:,None],optical=optical[:,None],
        full=y.reshape(len(x),-1))
def rngseq(seed,n):return np.random.default_rng(seed).uniform(-1,1,n)

