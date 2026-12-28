from phase import *
from scipy.integrate import solve_ivp
from scipy.optimize import root
@njit(cache=True)
def rhs(t,a,P,G,A,f,dc,dip,hydro):
    n=len(P);x=a.reshape(n,6);r=np.zeros_like(x)
    v=A*cos(2*pi*t*f)
    U=np.array([v+dip,-v,v-dip,-v,dc])
    for i in range(n):
        E=field(x[i,0],x[i,1],x[i,2],U,G)
        speed=np.sqrt(x[i,3:]@x[i,3:])
        Re=1.2*P[i,2]*speed*.001/1.82e-5
        for b in range(3):
            r[i,b]=x[i,3+b]
            r[i,3+b]=1e6*P[i,1]/P[i,0]*E[b]-P[i,3]*(1+.15*Re**.687)*x[i,3+b]
        r[i,5]-=9810
        for j in range(n):
            if i==j:continue
            d=x[i,:3]-x[j,:3];l=np.linalg.norm(d)
            r[i,3:]+=K*1e9*P[i,1]*P[j,1]/P[i,0]*d/l**3
            if hydro:r[i,3:]+=P[i,3]*.375*P[j,2]*1000/l*(x[j,3:]+d*(d@x[j,3:])/l**2)
    return r.ravel()
def dop(x,p,g,A,f,h=2,hydro=False):
    def deriv(t,z):return rhs(t,z,p,g,A,f,260.,0.,hydro)
    q=solve_ivp(deriv,[0,h/f],x.ravel(),method='DOP853',atol=1e-10,rtol=1e-9,t_eval=np.arange(1,h+1)/f,max_step=.1/f)
    assert q.success
    return q.y.T.reshape(h,len(p),6)
if __name__=='__main__':
    rows=[]
    for n,a,hz in [(1,2355.,50.),(2,2500.,80.),(8,2343.75,55.)]:
        p=particles(n)
        for steps in (64,128,256,512):
            y,s=steady(G,steps=steps) if n==8 else evolve(G,p,initial(n,center(G,p,260)),drive(500,a,hz),hz,steps)
            if s[0]:continue
            x=y[-1];d=dop(x,p,G,a,hz)
            q=evolve(G,p,x,drive(2,a,hz),hz,steps)[0]
            rows.append([n,steps,np.max(abs(q[:,:,:3]-d[:,:,:3]))*1e3,np.max(abs(q[:,:,3:]-d[:,:,3:])),np.max(abs(d[1,:,:3]-x[:,:3]))*1e3])
            if n==8 and steps==256:
                # Independent integration with an extra RF cycle in 60 nominal periods
                z=[]
                for hydro in [False,True]:
                    ctrl=dop(x,p,G,a,hz,120,hydro)
                    b=61/60
                    pulse=dop(x,p,G,a*b**1.7,hz*b,61,hydro)
                    result=dop(pulse[-1],p,G,a,hz,60,hydro)
                    v=read(y[-2:]);v=v[0]-v[1]
                    for name,tr in [('hold',ctrl),('slip',result)]:
                        W=read(tr)
                        print('dipole',hydro,name,((W[-20::2]-W[-19::2])@v/(v@v)).mean(),np.ptp(W[-20:,0]),flush=True)
                        np.save(out/f'dop_{name}{int(hydro)}.npy',tr)
    np.savetxt(out/'dop.csv',rows,delimiter=',',header='N,steps,worst_position_um,worst_velocity_mm_s,closure_um')
    # on-axis saddle check and pseudopotential
    p=particles();q=p[0,1]/p[0,0];z=center(G,p,260)
    def fieldx(u,x):return field(x,0.,z,u,G)[0]*q*1e6
    cap=-fieldx(drive(1,0.)[0,:5]*0+np.array([0.,0.,0.,0.,260.]),.0001)/.0001
    rf=-fieldx(np.array([1.,-1.,1.,-1.,0.]),.0001)/.0001
    rows=[]
    for hz in range(40,151,5):
        for a in range(500,4001,125):
            x=np.array([[.01,0.,z,0.,0.,0.]])
            k=cap+(a*rf)**2/(2*((2*pi*hz)**2+p[0,3]**2))
            M=np.eye(2)
            dt=1/(hz*512)
            for j in range(512):
                def fun(t,X):return np.stack((X[1],-(cap+rf*a*cos(2*pi*t/512))*X[0]-p[0,3]*X[1]))
                l=fun(j,M);m=fun(j+.5,M+.5*dt*l);h=fun(j+.5,M+.5*dt*m);r=fun(j+1,M+dt*h)
                M+=dt*(l+2*m+2*h+r)/6
            rows.append([hz,a,k,max(abs(np.linalg.eigvals(M)))])
    np.savetxt(out/'pseudo.csv',rows,delimiter=',',header='Hz,A,k_per_s2,radial_mu')

