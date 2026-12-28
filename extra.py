from model import *
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
import inspect
# Circular wall at R with four alternating RF sectors; exact Fourier series gradient
src=inspect.getsource(run).replace('def run','def sectors').replace('    ac[j,2]=','''    h6=(x+1j*y)/(1+((x+1j*y)*L/R)**4)
    ac[j,0]+=h*rf*(x-h6.real)
    ac[j,1]+=h*rf*(h6.imag-y)
    ac[j,2]=''')
exec(src)
rng=np.random.default_rng(382)
results=[]
for task in ['xor','rings']:
 file=np.load('raw/'+task+'.npz')
 X,y,T,b,p=[file[key] for key in ('X','y','T','b','p')]
 out=sectors(T,*p,base(len(T)))
 np.save('raw/sectors_'+task,out)
 print(task,'sectors',np.mean((out[:,0]<cut)==b),np.max(abs(out[:,0]-file['o'][:,0]))*1e6*L)
 # frozen Coulomb tangent including field-input product
 def lin(X,p):
  a=p[0];H=matrix(X,p)+np.diag([-a,-a,2*a])
  return np.linalg.inv(H)[:,2,2]*3*a**(2/3)
 print('tangent range',lin(T,p).min(),lin(T,p).max())
 # Repeated optimization with fresh training sets, same independent test
 for s in range(5):
  u,v=dataset(task,512,2100+s);pp,_=fit(u,v)
  results.append([task,s,*pp,((eq(T,pp)[:,2]<cut)==b).mean()])
 # Per-device DC adjustment on training data, hold c fixed
 for sigma in [.01,.05]:
  J=10;M=32;K=100
  P=base(J);P[:,:2]+=rng.normal(size=(J,2))*sigma
  aa=np.linspace(.84,1.12,15);loss=[]
  for a in aa:
   z=run(np.tile(X[:M],(J,1)),a,p[1],P.repeat(M,0),32,60)[:,0].reshape(J,M)
   loss.append(np.nan_to_num(np.logaddexp(0,(2*y[:M]-1)*(z-cut)*120),nan=100).mean(1))
  best=aa[np.argmin(loss,axis=0)]
  Z=[]
  for j in range(J):
   Z.append([run(T[:K],a,p[1],P[j:j+1].repeat(K,0))[:,0] for a in [p[0],best[j]]])
  Z=np.array(Z);hit=((Z<cut)==b[:K])&np.isfinite(Z)
  np.savez('raw/cal_%s_%s'%(task,sigma),P=P,loss=loss,best=best,Z=Z)
  print('cal',task,sigma,hit.mean((0,2)),hit.mean(2).std(0),flush=True)
np.savetxt('data/repeats.txt',results,fmt='%s')

