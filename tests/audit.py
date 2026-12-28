from model import *
from scipy.stats import binomtest
import csv
for key in ['xor','rings']:
 d=np.load('raw/'+key+'.npz');T=d['T'];b=d['b']
 vals=np.array([((eq(T,p[:2])[:,2]<cut)==b).mean() for p in np.loadtxt('raw/random'+key+'.txt')])
 np.savetxt('data/fixed_'+key+'.txt',vals)
 print(key,np.percentile(vals,[10,50,90]),sum(vals==1),'margin',abs(d['o'][:,0]-cut).min()*L*1e6)
 for s in [.01,.05]:
  z=np.load('raw/cal_%s_%s.npz'%(key,s))['Z']
  h=(((z<cut)==b[:100])&np.isfinite(z)).mean(2)
  rng=np.random.default_rng(71);delta=h[:,1]-h[:,0]
  print(s,np.quantile(rng.choice(delta,(20000,10)).mean(1),[.025,.975]))
for f0 in ['bench','stress']:
 assert all(0<=float(i['acc'])<=1 for i in csv.DictReader(open('data/'+f0+'.csv')))
fl=np.loadtxt('data/floquet.txt')
assert max(fl[:,4])<1 and max(abs(fl[:,5]-np.exp(-6*gam/f)))<1e-7
assert max(abs(fl[:,2]-fl[:,-1]))<.00005
print('checks pass')

