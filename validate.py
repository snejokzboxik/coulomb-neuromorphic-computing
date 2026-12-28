from model import *
from scipy.integrate import solve_ivp
from scipy.stats import qmc,spearmanr
def verify(X,p):
 H=matrix(X[None,:],p)[0]-np.diag([2.1,2.1,0])
 def rhs(t,Y):
  u=Y[:3];v=Y[3:6];h=H+A*np.cos(Om*t)*np.diag([1,-1,0]);r=np.linalg.norm(u)
  res=np.r_[v,w*w*(u/r**3-h@u)-gam*v]
  if len(Y)==6:return res
  b=np.zeros((6,6));b[:3,3:]=np.eye(3);b[3:,3:]=-gam*np.eye(3)
  for mode in [0,1]:
   b[3:,:3]=w*w*(-h+mode*(np.eye(3)-3*np.outer(u,u)/r**2)/r**3)
   idx=6+36*mode
   res=np.r_[res,(b@Y[idx:idx+36].reshape(6,6)).ravel()]
  return res
 def sim(y,t):return solve_ivp(rhs,[0,t],y,method='DOP853',rtol=2e-10,atol=2e-12,dense_output=True).sol
 y=sim([0,0,1,0,0,0],.8)
 F=sim(np.r_[y(.8),np.tile(np.eye(6).ravel(),2)],1/f)
 end=F(1/f);mu=np.linalg.eigvals(end[6:].reshape(2,6,6)).ravel()
 z=F(np.arange(1024)/1024/f)[2].mean()
 return [*X,z,np.max(abs(end[:6]-y(.8))),max(abs(mu)),np.prod(mu).real,*[run(X[None,:],*p,base(1),s,144)[0,0] for s in [32,64,128,256]]]
rows=[]
for task in ['xor','rings']:
 d=np.load('raw/'+task+'.npz');p=d['p']
 for X in [[1.,1.],[1.,-1.],[.38,0],[0.,1.]]:
  rows.append(verify(np.array(X),p))
 print(task,'dmin rmax vmax',d['o'][:,1].min(),d['o'][:,2:4].max(0),'max diff um',abs(d['z']-d['o'][:,0]).max()*L*1e6)
np.savetxt('data/floquet.txt',rows)
print(np.array(rows),np.exp(-6*gam/f))
# conservative relative motion, dimensionless
def energy(h):
 u=np.array([.15,0.,1.1]);v=np.zeros(3);H=np.diag([1.4,1.8,1])
 def force(u):return u/np.linalg.norm(u)**3-H@u
 def E():return .5*(u@H@u+v@v)+1/np.linalg.norm(u)
 e=E();err=0
 for i in range(round(100/h)):
  v+=h/2*force(u);u+=h*v;v+=h/2*force(u);err=max(err,abs(E()/e-1))
 return err
print('energy',*[energy(h) for h in [.04,.02,.01]])
# independent particle stability with gravity compensated and trace-free DC
d,r,q,V,F,r0,dc=qmc.LatinHypercube(7,seed=73).random(4096).T
d=np.array([10,20,30,50,75,100,150])[(7*d).astype(int)]*1e-6
r=np.array([300,1050,2200,2500,3950])[(5*r).astype(int)]
q=300**q*1e-15;V=300*10**V;F=40*10**F;r0=.002+.006*r0;dc=10*20**dc
mass=pi*r*d**3/6;g=3*pi*eta*d/mass/(1+132e-9*1.257/d);om=2*pi*F
# RK4 in phase
x=np.tile(np.eye(2),(len(d),1,1))
def der(t,x):
 b=q/mass*(V*np.cos(t)-dc/2)/r0**2/om**2
 return np.stack((x[:,1],-b[:,None]*x[:,0]-g[:,None]/om[:,None]*x[:,1]),1)
h=2*pi/512
for j in range(512):
 t=j*h;l=der(t,x);n=der(t+h/2,x+h*l/2);o=der(t+h/2,x+h*n/2);x+=h*(l+2*n+2*o+der(t+h,x+h*o))/6
mu=abs(np.linalg.eigvals(x)).max(1)
Y=np.c_[d,r,q,V,F,r0,dc,g/om,q*V/mass/r0**2/om**2,k*q/(d/2)**2,9.81*mass/q,mu]
np.savetxt('data/lhs.csv',Y,delimiter=',',header='d,rho,Q,V,f,R,DC,gamma_om,alpha,Es,Eg,mu')
print(sum(mu<1),sum((mu<1)&(Y[:,9]<3e6)&(Y[:,10]<1e5)),spearmanr(Y[:,:7],mu<1).statistic[-1])

