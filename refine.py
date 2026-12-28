from model import *
for key in ['xor','rings']:
 d=np.load('raw/'+key+'.npz');T=d['T'];b=d['b']
 for s in [128,256]:
  z=run(T,*d['p'],base(len(T)),s)
  np.save('raw/%s%d'%(key,s),z)
  print(key,s,((z[:,0]<cut)==b).mean(),abs(z[:,0]-cut).min()*L*1e6,abs(z[:,0]-d['o'][:,0]).max()*L*1e6,flush=True)

