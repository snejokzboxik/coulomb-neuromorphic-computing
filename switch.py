from dynamic import *
import inspect
src=inspect.getsource(evolve).replace('def evolve','def pulse').replace('  for i in range(n):\n   for j','''  if 100*s<=t<101*s or (100+delay)*s<=t<(101+delay)*s:
   for i in range(n):
    ac[i,0]-=amp*(x[i,2]**2-x[i,0]**2)
    ac[i,2]-=amp*2*x[i,0]*x[i,2]
  for i in range(n):
   for j''')
exec(src)
diag=np.array([2.25,5.,1.])
x,_=find(3,np.diag(diag));x=x[x[:,2].argsort()]
if x[1,0]>0:x[:,0]*=-1
rows=[]
for a in np.arange(.1,2.01,.05):
 for delay in [2,5,15,300]:
  r,lo,hi=pulse(x.copy(),diag,96,320,0,a,delay)
  z=r[:,1,0]-r[:,[0,2],0].mean(1)
  rows.append([a,delay,lo,hi,z[100],z[100:].max(),z[-1],np.argmax(z[100:]>0)])
np.savetxt('data/switch.txt',rows)
for delay in [2,5,15,300]:
 a=np.array(rows);print(delay,a[(a[:,1]==delay)&(a[:,6]>0)][:1])
# Adjoint and equilibrium propagation for squared target
for task in ['xor','rings']:
 d=np.load('raw/'+task+'.npz');X=d['X'][:40];y=d['y'][:40];p=np.array([1.,.1])
 u=eq(X,p);r=np.linalg.norm(u,axis=1)[:,None,None]
 K=matrix(X,p)+(3*u[:,:,None]*u[:,None,:]/r**2-np.eye(3))/r**3
 target=cut+.02*(1-2*y);g=np.zeros_like(u);g[:,2]=u[:,2]-target
 lam=np.linalg.solve(K,g[:,:,None])[:,:,0]
 for delta in np.eye(2):
  M=matrix(X,p+delta)-matrix(X,p)
  adj=-np.einsum('ij,ijk,ik->i',lam,M,u)
  def loss(v):return .5*(eq(X,v)[:,2]-target)**2
  fd=(loss(p+delta*1e-5)-loss(p-delta*1e-5))/2e-5
  def ep(b):
   v=u.copy();H=matrix(X,p)
   for j in range(6):
    r=np.linalg.norm(v,axis=1)[:,None,None]
    A=H+(3*v[:,:,None]*v[:,None,:]/r**2-np.eye(3))/r**3+b*np.diag([0,0,1])
    F=(H@v[:,:,None])[:,:,0]-v/r[:,:,0]**3
    F[:,2]+=b*(v[:,2]-target)
    v-=np.linalg.solve(A,F[:,:,None])[:,:,0]
   return .5*np.einsum('ij,ijk,ik->i',v,M,v)
  print(task,delta,abs(adj-fd).max(),abs(adj-(ep(.001)-ep(-.001))/.002).max())


