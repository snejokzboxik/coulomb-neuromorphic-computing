from model import *
from sklearn.linear_model import LogisticRegression
from scipy.stats import binomtest
import csv
# Independent relative RF integrator, streaming inputs, no state reset.
@njit
def stream(X,a,c,periods,steps,hydro=0):
 h=1/f/steps;u=np.array([0.,0.,1.]);v=np.zeros(3);out=np.zeros(len(X))
 for i in range(len(X)):
  for j in range(periods*steps):
   for stage in range(2):
    x,y,z=u;rf=A*np.cos(2*pi*(j+stage)/steps)
    acc=w*w*(u/np.linalg.norm(u)**3-np.array([(rf-a/2)*x+c*y+B*X[i,0]*z,(-rf-a/2)*y+c*x+B*X[i,1]*z,a*z+B*(X[i,0]*x+X[i,1]*y)]))
    if hydro:
     n=u/np.linalg.norm(u)
     acc-=gam*3*D/(8*L*np.linalg.norm(u))*(v+(v@n)*n)
    if stage==0:
     v+=h/2*(acc-gam*v);u+=h*v
    else:v=(v+h/2*acc)/(1+h/2*gam)
   if j>=(periods-6)*steps:out[i]+=u[2]/(6*steps)
 return out
rng=np.random.default_rng(171)
for key in ['xor','rings']:
 d=np.load('raw/'+key+'.npz');X,y,T,b,p=[d[z] for z in ('X','y','T','b','p')]
 for cycles in [10,20,40,90]:
  z=stream(T,*p,cycles,64)
  np.save('raw/stream%s%d'%(key,cycles),z)
  print(key,cycles,((z<cut)==b).mean())
 z=stream(T,*p,90,64,1)
 print('Oseen',((z<cut)==b).mean())
 # Fixed anisotropic settings drawn independently of training. Readout fit on train only.
 vals=[]
 for a,c in rng.uniform([.84,-.32],[1.12,.32],(100,2)):
  tr=eq(X,[a,c])[:,2:]*100
  lr=LogisticRegression(C=1000).fit(tr,y)
  vals.append([a,c,lr.score(eq(T,[a,c])[:,2:]*100,b)])
 print('random',np.percentile(np.array(vals)[:,2],[10,50,90]),sum(i[2]==1 for i in vals))
 np.savetxt('raw/random'+key+'.txt',vals)
 # Analytical form of the linearized Coulomb force around zero input
 a=p[0];H=matrix(T,p)+np.diag([-a,-a,2*a])
 print('linear stability',np.linalg.eigvalsh(H).min())
 # Direction-independent position shrink/expansion
 for xx in [init,p]:
  u=eq(np.array([[1.,-1.]]),xx)[0];print('pair',xx,np.linalg.norm(u)*L*1e6,k*Q**2/(L*np.linalg.norm(u))**3*1e9)
with open('data/charges.csv','w',newline='') as ff:
 wr=csv.writer(ff);wr.writerow('d_um density q_fC mass_kg Es_Vm Eg_Vm gamma_s Kn'.split())
 for d in np.array([10,20,30,50,75,100,150])*1e-6:
  for density in [300,1050,2200,2500,3950]:
   for q in np.array([1,3,10,30,60,100,200,300])*1e-15:
    mass=pi*density*d**3/6
    wr.writerow([d*1e6,density,q*1e15,mass,4*k*q/d**2,9.81*mass/q,3*pi*eta*d/mass/(1+1.257*132e-9/d),132e-9/d])

