from verify import *
from scipy.integrate import solve_ivp
def trace(y,A,n):
    def fun(t,x):return rhs(t,x,P,G,A,f,260.,0.,True)
    def stop(t,x):
        r=x.reshape(-1,6)[:,:3]
        return min(r[:,2].min()-.4,6.1-r[:,2].max(),2.5-np.linalg.norm(r[:,:2],axis=1).max(),pdist(r).min()-.04)
    stop.terminal=True
    z=solve_ivp(fun,[0,n/f],y.ravel(),method='DOP853',rtol=1e-7,atol=1e-8,t_eval=np.arange(1,n+1)/f,events=stop,max_step=.1/f)
    if not z.success or z.status:return None
    return z.y.T.reshape(n,8,6)
x=steady(G,steps=256)[0][-1]
rows=[]
for amp in [2250.,2300.,2343.75,2375.,2400.,2425.,2450.,2475.,2500.,2550.]:
    z=trace(x,amp,200)
    if z is None:rows.append([amp,1,np.nan,np.nan,np.nan]);continue
    q=z[-40:,:,:3];v=read(z[-40:])
    rows.append([amp,0,np.sqrt(np.mean(np.diff(q,axis=0)**2)),np.sqrt(np.mean((q[2:]-q[:-2])**2)),np.linalg.norm((v[::2]-v[1::2]).mean(0))])
    print(rows[-1],flush=True)
np.savetxt(out/'oseen.csv',rows,delimiter=',',header='A,exit,dT,d2T,norm')

