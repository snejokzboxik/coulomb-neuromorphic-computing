from responses import *
from scipy.integrate import solve_ivp
from concurrent.futures import ThreadPoolExecutor
import csv
G=load()
def single(g,gname,n,A,f,d,ne,steps,drag):
    p=particles(n,d,ne);x=initial(n,center(g,p,260));x[0,0]+=.04
    u=drive(600,A,f,260.)
    a,s=evolve(g,p,x,u,f,steps,drag,samples=8)
    st=a[-800:,:,:3]
    state=[gname,n,A,f,d,steps,drag,*s[:6]]
    if s[0]:return state+[np.nan]*5
    # finite differences of two-drive-period map, velocities scaled by angular frequency
    y=a[-1];scale=np.tile([1,1,1,2*pi*f,2*pi*f,2*pi*f],n).reshape(n,6)
    T=2
    def F(x):return (evolve(g,p,x,u[:T],f,steps,drag)[0][-1]/scale).ravel()
    err=max(abs(F(y)-(y/scale).ravel()))
    mu=np.nan
    if err<1e-5:
        h=1e-6
        M=np.array([(F(y+h*scale*b.reshape(n,6))-F(y-h*scale*b.reshape(n,6)))/(2*h) for b in np.eye(n*6)])
        if np.isfinite(M).all():mu=max(abs(np.linalg.eigvals(M)))
    rms=lambda j:np.sqrt(np.mean((st[8*j:]-st[:-8*j])**2))
    if gname=='nominal' and steps==128 and drag==1:
        np.savez_compressed(out/f'trace{n}_{A}.npz',trajectory=a[-1600:],P=p)
    return state+[rms(1),rms(2),err,mu,np.log(mu)*f/T]
def conditional(par):
    n,A,mode,gain=par
    P=particles(n);x=initial(n,center(G,P,260.))
    delta=np.random.default_rng(27).normal(size=x.shape)
    scales=np.array([1.,1.,1.,500.,500.,500.])
    delta=delta/np.linalg.norm(delta)*1e-6*scales
    F=80.;u=schedule(rngseq(882,700),mode=mode,gain=gain,A=A)
    logs=[];alt=x.copy();alt[0,0]+=.005;separation=[]
    for j in range(0,len(u),5):
        def push(y):return evolve(G,P,y,u[j:j+5],F,64)[0][-1]
        yp=push(x+delta);alt=push(alt);x=push(x)
        a=np.linalg.norm((yp-x)/scales)
        if not np.isfinite(a) or a<1e-16:break
        delta=(yp-x)*1e-6/a
        logs.append(np.log(a/1e-6)*F/5)
        separation.append(np.linalg.norm((alt-x)/scales))
    return par+[len(logs),np.mean(logs[40:90]) if len(logs)>=90 else np.nan,np.mean(logs[90:]) if len(logs)==140 else np.nan,separation[-1] if separation else np.nan],np.array([logs,separation])
if __name__=='__main__':
    rows=[]
    for key in ['nominal','medium','fine','shell','offset']:
        g=load(key)
        for args in [(1,2355,50,40,80000),(1,2950,50,30,33750),(8,2343.75,55,40,80000),(2,2500,80,40,80000)]:
            for steps in ([64,128,256] if key=='nominal' else [128]):
                for dr in ([0,1,2,3] if key=='nominal' and steps==128 else [1]):
                    rows.append(single(g,key,*args,steps,dr))
    with open(out/'floquet.csv','w',newline='') as fp:
        w=csv.writer(fp);w.writerow('geometry N A Hz d steps drag status periods min_mm speed rmax zmin dT d2T residual radius exponent'.split());w.writerows(rows)
    params=[[n,A,'both',gain] for n in [1,2,8,16,32] for A in [1800,2000,2250,2500,2750,3000,3250,3500,3750] for gain in [0.,1.]]
    with ThreadPoolExecutor(6) as pool:res=list(pool.map(conditional,params))
    with open(out/'conditional.csv','w',newline='') as fp:
        w=csv.writer(fp);w.writerow('N A mode gain blocks exp_early exp_late final_sep'.split());w.writerows(r for r,z in res)
    np.savez_compressed(out/'lyap.npz',**{str(i):z for i,(r,z) in enumerate(res)})

