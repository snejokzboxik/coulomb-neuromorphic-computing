from model import *
from scipy.spatial.distance import pdist
from scipy.optimize import minimize
from scipy.stats import qmc,spearmanr
rng=np.random.default_rng(725)
def find(n,H,x=None):
 i,j=np.triu_indices(n,1)
 def obj(y):
  x=y.reshape(n,3);u=x[i]-x[j];r=np.linalg.norm(u,axis=1)
  force=.5*u/r[:,None]**3
  grad=x@H
  E=(x*grad).sum()/2+.5*(1/r).sum()
  for b in range(3):
   grad[:,b]+=np.bincount(j,force[:,b],n)-np.bincount(i,force[:,b],n)
  return E,grad.ravel()
 if x is None:x=rng.normal(size=(n,3))*n**(1/3)*.4
 res=minimize(obj,x.ravel(),jac=True,method='L-BFGS-B',options={'ftol':1e-14,'gtol':1e-10,'maxiter':2000,'maxcor':25})
 return res.x.reshape(n,3),abs(res.jac).max()
def blocks(u):
 r=np.linalg.norm(u,axis=-1)[:,None,None];v=u[:,:,None]/r
 return .5*(3*v*v.transpose(0,2,1)-np.eye(3))/r**3
def hess(x,H):
 n=len(x);i,j=np.triu_indices(n,1);K=np.zeros((n,n,3,3))
 K[i,j]=K[j,i]=-blocks(x[i]-x[j]);K[range(n),range(n)]=H-K.sum(1)
 return K.transpose(0,2,1,3).reshape(n*3,n*3)
def analyze(x,H):
 n=len(x);K=hess(x,H);i,j=np.triu_indices(n,1)
 F=[x@np.diag([1,-1,0]),x@np.diag([-.5,-.5,1])]
 for b,c in [(0,1),(0,2),(1,2)]:
  M=np.zeros((3,3));M[b,c]=M[c,b]=1;F.append(x@M)
 # gradients of harmonic cubic potentials Re[(x+i y)^3]/(3R)
 for b,c in [(0,1),(1,0),(2,0),(0,2),(1,2),(2,1)]:
  G=np.zeros_like(x);G[:,b]=x[:,b]**2-x[:,c]**2;G[:,c]=-2*x[:,b]*x[:,c];F.append(G*L/R)
 F.append(x[:,[1,0,0]]*x[:,[2,2,1]]*L/R)
 dx=np.linalg.solve(K,-np.array(F).reshape(len(F),-1).T).T.reshape(len(F),n,3)
 u=x[i]-x[j]
 def jac(e):
  return np.stack([((blocks(u-e*v)-blocks(u+e*v))/(2*e)).ravel() for v in dx[:,i]-dx[:,j]],1)*m*w**2/U
 J=jac(1e-6)
 s=np.linalg.svd(J,compute_uv=False)
 return np.linalg.eigvalsh(K),s,np.linalg.svd(J[:,:5],compute_uv=False),np.linalg.norm(J-jac(5e-7))/np.linalg.norm(J)
if __name__=='__main__':
 H=np.diag([1.44,1.76,1.]);rows=[]
 for n in [2,3,4,8,16,32,64,128,256,512]:
  x,e=find(n,H);np.save('raw/x%d'%n,x)
  if n<=128:
   h,s,t,err=analyze(x,H);np.savez('data/s%d'%n,h=h,s=s,t=t)
   more=[h[0],sum(t>t[0]*1e-6),sum(s>s[0]*1e-6),s[0]/s[s>s[0]*1e-6][-1],err]
  else:more=[np.nan]*5
  rows.append([n,e,pdist(x).min()*L*1e6,np.linalg.norm(x,axis=1).max()*L*1e3,*more]);print(rows[-1],flush=True)
 np.savetxt('data/scale.csv',rows,delimiter=',',header='N,residual,min_um,max_mm,min_eig,rank5,rank12,cond12,err')
 for name,H0 in [('line',[12,15,1]),('zig',[3,15,1]),('plane',[1,12,1.1]),('cloud',[1.44,1.76,1])]:
  x,e=find(6,np.diag(H0));np.savez('raw/'+name,x=x,h=np.linalg.eigvalsh(hess(x,np.diag(H0))))
 # N=3 bidirectional continuation
 z=[]
 for branch,seq in enumerate([np.linspace(3,1.6,141),np.linspace(1.6,3,141)]):
  x=None
  for a in seq:
   H0=np.diag([a,5,1])
   if x is not None:x+=rng.normal(size=x.shape)*1e-4
   x,e=find(3,H0,x);z.append([branch,a,np.ptp(x[:,0]),np.linalg.eigvalsh(hess(x,H0))[0]])
 np.savetxt('data/transition.txt',z)

