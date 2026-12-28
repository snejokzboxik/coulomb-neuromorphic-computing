import numpy as np
from scipy.optimize import minimize
from numba import njit
from numpy import pi
D=30e-6; Q=60e-15; rho=3950; eta=1.82e-5; m=rho*pi*D**3/6
gam=3*pi*eta*D/m/(1+2*66e-9/D*1.257)
w=80.; f=180.; Om=2*pi*f; R=.003; k=8.98755179e9
L=(2*k*Q**2/m/w**2)**(1/3); U=m*w*w*R**2/Q
A=np.sqrt(4.2*(Om**2+gam**2))/w
B=.36; cut=.95
def matrix(X,p):
 a,c=p
 H=np.zeros((len(X),3,3))
 H[:,0,0]=H[:,1,1]=2.1-a/2; H[:,2,2]=a
 H[:,0,1]=H[:,1,0]=c
 H[:,:2,2]=H[:,2,:2]=B*X
 return H
def eq(X,p):
 h,v=np.linalg.eigh(matrix(X,p))
 return v[:,:,0]*np.sign(v[:,2,:1])*h[:,:1]**(-1/3)
def dataset(task,n,seed):
 r=np.random.default_rng(seed); t=r.uniform(0,2*pi,n)
 y=r.integers(2,size=n)
 if task=='rings':X=np.c_[np.cos(t),np.sin(t)]*(.38+.62*y[:,None])+r.normal(0,.055,(n,2))
 elif task=='moons':
  t=t/2; X=np.c_[(1-2*y)*np.cos(t)+y-.5,(1-2*y)*np.sin(t)+.5*y-.25]*.75+r.normal(0,.06,(n,2))
 else:
  X=r.choice([-1.,1.],(n,2));y={'xor':X.prod(1)<0,'and':X.sum(1)>0,'or':X.sum(1)>=0}[task];X+=r.normal(0,.06,X.shape)
 return X,y.astype(int)
bounds=[(.84,1.12),(-.32,.32)]
init=[.86,0.]
def fit(X,y,method='L-BFGS-B'):
 trace=[]
 def loss(p):
  z=eq(X,p)[:,2]
  val=np.logaddexp(0,(2*y-1)*(z-cut)*120).mean()
  trace.append([*p,val]);return val
 res=minimize(loss,init,bounds=bounds,method=method)
 return res.x,np.array(trace)
# SI time, lengths in pair spacings. Velocity Verlet with implicit half drag.
@njit
def run(X,a,c,par,steps=64,cycles=90):
 out=np.zeros((len(X),7))
 for i in range(len(X)):
  d1,d2,q1,q2,vol,err,flow,vis,phase,jit,sn,thermal=par[i]
  r=np.zeros((2,3));v=r.copy();ac=r.copy()
  r[0,2]=.5;r[1,2]=-.5;r[0,0]=jit
  dt=1/f/steps;lo=1e9;hi=0.;peak=0.
  for s in range(steps*cycles+1):
   u=r[0]-r[1];l=np.sqrt(u@u)
   lo=min(lo,l);hi=max(hi,np.sqrt(max(r[0]@r[0],r[1]@r[1])))
   if hi*L>R or lo*L<(d1+d2)*D/2:
    out[i,0]=np.nan;break
   rf=A*vol*np.cos(2*pi*s/steps+phase)
   for j in range(2):
    d=d1 if j==0 else d2;q=q1 if j==0 else q2
    x,y,z=r[j];h=q/d**3;g=gam*vis/d**2
    speed=np.sqrt(v[j]@v[j])*L;peak=max(peak,speed)
    if sn:g*=1+.15*(1.2*speed*d*D/eta)**.687
    ac[j,0]=-h*((rf-a/2+err)*x+c*y+B*X[i,0]*z)
    ac[j,1]=-h*((-rf-a/2-err)*y+c*x+B*X[i,1]*z)+(h-1)*9.81/L/w**2+g*flow/L/w**2
    ac[j,2]=-h*(B*(X[i,0]*x+X[i,1]*y)+a*z)
    for b in range(3):
     acc=w*w*(ac[j,b]+(.5-j)*q1*q2*u[b]/d**3/l**3)
     if s>0:v[j,b]=(v[j,b]+dt*acc/2)/(1+dt*g/2)
     if thermal>0:v[j,b]+=np.sqrt(2*g*1.380649e-23*thermal*dt/(m*d**3))/L*np.random.randn()
     v[j,b]+=dt*(acc-g*v[j,b])/2
     r[j,b]+=dt*v[j,b]
   if s>steps*(cycles-6):
    out[i,0]+=u[2]/(6*steps);out[i,4:7]+=u/(6*steps)
  out[i,1:4]=np.array([lo,hi,peak])
 return out
def base(n):
 return np.tile(np.array([1.,1,1,1,1,0,0,1,0,0,0,0]),(n,1))
@njit
def seednum():np.random.seed(111)
if __name__=='__main__':
 print(m,gam,L,U,A,A*U)
 for task in ['xor','rings','moons','and','or']:
  X,y=dataset(task,512,12);p,tr=fit(X,y);z=eq(X,p)[:,2]
  print(task,p,((z<cut)==y).mean(),z.min(),z.max())
  if task=='rings':
   for s in [32,64,128]:
    o=run(X[:40],*p,base(40),s)
    print(s,o[:1],abs(o[:,0]-z[:40]).mean())

