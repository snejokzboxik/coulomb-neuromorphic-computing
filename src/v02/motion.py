"""SI mass/charge/time, lengths in mm. Positive z upward. State (N,6)."""
from field import *
from math import cos,sin
from numba import njit
K=8.9875517923e9
e=1.602176634e-19
def particles(n=1,d=40.,ne=80000.,rho=2200.,eta=1.82e-5):
    a=np.broadcast_to(d,(n,))*1e-6
    m=pi/6*a**3*rho
    Q=np.broadcast_to(ne,(n,))*e
    return np.column_stack((m,Q,a,3*pi*eta*a/m/(1+1.257*132e-9/a)))
def center(G,P,dc):
    z=np.linspace(.42,5.8,270)
    E=np.array([field(0.,0.,v,np.array([0.,0.,0.,0.,dc]),G)[2] for v in z])
    return float(np.interp(9.81/(P[:,1]/P[:,0]).mean()/1000,E[::-1],z[::-1]))
def initial(n,z,seed=13):
    x=np.zeros((n,6))
    x[:,:3]=np.random.default_rng(seed).normal(size=(n,3))*.055*n**(1/3)
    if n<=4:
        x[:,:3]*=.18;x[:,2]=(np.arange(n)-(n-1)/2)*.14
    else:
        m=int(np.ceil(n**(1/3)))
        pts=np.indices((m,m,m)).reshape(3,-1).T-(m-1)/2
        x[:,:3]=pts[np.argsort(np.linalg.norm(pts,axis=1))[:n]]*.115+x[:,:3]*.04
    x[:,2]+=z
    return x
# Per RF-sized interval: peak, Hz, cap DC, dipoles, phase offset, extra axial field (V/mm)
def drive(n,A=2300.,f=80.,dc=260.):
    return np.tile(np.array([A,f,dc,0.,0.,0.,0.],float),(n,1))
@njit(cache=True,nogil=True)
def evolve(G,P,X,S,ref,steps=64,drag=1,flow=0.,coupling=1.,temp=0.,seed=0,phase=0.,samples=1):
    n=len(P);x=X.copy();a=np.zeros((n,3));u=np.zeros(5)
    y=np.zeros((len(S)*samples,n,6));dt=1/(ref*steps)
    lo=100.;peak=0.;radius=0.;bottom=10.;status=0
    if temp>0:np.random.seed(seed)
    for it in range(len(S)*steps+1):
        idx=min(it//steps,len(S)-1)
        A,f,dc,dx,dy,ph,ez=S[idx]
        rf=A*cos(phase);neg=-A*cos(phase+ph)
        u[0]=rf+dx;u[1]=neg+dy;u[2]=rf-dx;u[3]=neg-dy;u[4]=dc
        for i in range(n):
            xx,yy,zz=x[i,0],x[i,1],x[i,2]
            radius=max(radius,sqrt(xx*xx+yy*yy));bottom=min(bottom,zz)
            if not (.4<=zz<=6.1 and xx*xx+yy*yy<=2.5**2):
                status=1;break
            E=field(xx,yy,zz,u,G)
            for b in range(3):a[i,b]=1e6*(P[i,1]/P[i,0])*(E[b]+(ez if b==2 else 0))
            a[i,2]-=9810.
        if status:break
        for i in range(n):
            for j in range(i):
                r2=0.
                for b in range(3):r2+=(x[i,b]-x[j,b])**2
                lo=min(lo,sqrt(r2))
                if r2<=(500*(P[i,2]+P[j,2]))**2:
                    status=2;break
                fac=1e9*coupling*K*P[i,1]*P[j,1]/(r2*sqrt(r2))
                for b in range(3):
                    F=fac*(x[i,b]-x[j,b])
                    a[i,b]+=F/P[i,0];a[j,b]-=F/P[j,0]
            if status:break
        if status:break
        for i in range(n):
            r=0.
            for b in range(3):r+=(x[i,b+3]-(flow if b==0 else 0))**2
            speed=sqrt(r)*.001;peak=max(peak,speed)
            Re=1.2*speed*P[i,2]/1.82e-5
            gamma=P[i,3]
            if drag==0:gamma*=1+1.257*132e-9/P[i,2]
            if drag==1:gamma*=1+.15*Re**.687
            if drag==3:gamma*=1+.1875*Re
            for b in range(3):
                acc=a[i,b]+(gamma*flow if b==0 else 0.)
                v=x[i,3+b]
                if it>0:v=(v+dt*acc*.5)/(1+dt*gamma*.5)
                if temp>0 and it>0:v+=sqrt(2*P[i,3]*1.380649e-23*temp*dt/P[i,0])*1e3*np.random.randn()
                if it>0 and it%(steps//samples)==0:
                    t=it//(steps//samples)-1;y[t,i,b]=x[i,b];y[t,i,b+3]=v
                v+=dt*.5*(acc-gamma*v)
                x[i,b]+=dt*v;x[i,b+3]=v
        if it<len(S)*steps:phase+=2*pi*f*dt
    if status:y[(max(0,it-1))//(steps//samples):]=np.nan
    return y,np.array([status,it/steps,lo,peak,radius,bottom,phase])



