from model import *
from scale import find
@njit
def evolve(x,diag,s,periods,kind,amp,delay):
 n=len(x);v=np.zeros_like(x);dt=1/f/s;ac=v.copy()
 out=np.zeros((periods+1,n,3));lo=100.;hi=0.
 a=np.sqrt(diag.sum()/2/2.1)*A
 for t in range(s*periods+1):
  if t%s==0:out[t//s]=x
  rf=a*np.cos(2*pi*t/s);xx=diag[0]-diag.sum()/2+rf;yy=diag[1]-diag.sum()/2-rf
  tilt=0.;push=0.
  if kind==1 and (t<s or delay*s<=t<(delay+1)*s):tilt=amp
  if kind==2:tilt=amp*np.sin(2*pi*t/(15*s))
  if kind==3:push=amp*np.sin(2*pi*t/(15*s))
  for i in range(n):
   hi=max(hi,x[i]@x[i])
   ac[i,0]=-xx*x[i,0]-tilt*x[i,2]+push
   ac[i,1]=-yy*x[i,1]
   ac[i,2]=-diag[2]*x[i,2]-tilt*x[i,0]
  for i in range(n):
   for j in range(i):
    r=0.
    for b in range(3):r+=(x[i,b]-x[j,b])**2
    lo=min(lo,r)
    if r<(D/L)**2 or hi>(R/L)**2:return out,np.sqrt(lo),np.sqrt(hi)
    fac=.5/r**1.5
    for b in range(3):
     force=fac*(x[i,b]-x[j,b]);ac[i,b]+=force;ac[j,b]-=force
  for i in range(n):
   for b in range(3):
    acc=w*w*ac[i,b]
    if t>0:v[i,b]=(v[i,b]+dt*acc/2)/(1+dt*gam/2)
    v[i,b]+=dt/2*(acc-gam*v[i,b]);x[i,b]+=dt*v[i,b]
 return out,np.sqrt(lo),np.sqrt(hi)
if __name__=='__main__':
 for n in [2,3,4,8,16,32,64,128]:
  x=np.load('raw/x%d.npy'%n)
  r,lo,hi=evolve(x,np.array([1.44,1.76,1]),64,120,0,0.,0)
  print(n,lo*L*1e6,hi*L*1e3,np.max(abs(r[-1]-r[-2]))*L*1e6,flush=True)
  np.save('raw/rf%d'%n,r)
 for n in [1,2,4,8]:
  x=np.load('raw/x%d.npy'%n) if n>1 else np.zeros((1,3))
  for kind in [1,2,3]:
   for delay in ([2,5,20,200] if kind==1 else [0]):
    r,lo,hi=evolve(x.copy(),np.array([1.44,1.76,1]),64,150,kind if n>1 or kind!=1 else 1,.1,delay)
    z=(r[:,:,0]-x[:,0])*L*1e6
    ph=np.exp(-2j*pi*np.arange(75)/15)@z[-75:]*2/75
    np.save('raw/mode%d_%d_%d'%(n,kind,delay),r)
    if n==2:print('mode',kind,delay,abs(z).max(),abs(z[-1]).max(),ph)

