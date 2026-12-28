from dynamic import *
import inspect
exec(inspect.getsource(evolve).replace('def evolve','def classify').replace('  for i in range(n):\n   for j','''  for i in range(n):
   ac[i,0]-=c*x[i,1]+bx*x[i,2]
   ac[i,1]-=c*x[i,0]+by*x[i,2]
   ac[i,2]-=bx*x[i,0]+by*x[i,1]
  for i in range(n):
   for j''').replace('kind,amp,delay','kind,amp,delay,c,bx,by'))
for task in ['xor','rings']:
 d=np.load('raw/'+task+'.npz');a,c=d['p'];di=np.array([2.1-a/2,2.1-a/2,a])
 for n in [2,3,4,8,16,32]:
  x=np.load('raw/x%d.npy'%n)
  def signals(X):
   res=[]
   for u,v in X:
    r,lo,hi=classify(x.copy(),di,32,90,0,0.,0,c,B*u,B*v)
    res.append([np.ptp(r[-6:,:,2],axis=1).mean(),lo,hi])
   return np.array(res)
  train=signals(d['X'][:64]);test=signals(d['T'][:100])
  y=d['y'][:64];b=d['b'][:100]
  opts=[(np.mean(((train[:,0]-t)*sign<0)==y),sign,t) for t in train[:,0] for sign in [1,-1]]
  _,sign,t=max(opts);score=(((test[:,0]-t)*sign<0)==b).mean()
  print(task,n,sign,t,score,test[:,1].min(),test[:,2].max(),flush=True)
  np.savez('raw/transfer_%s%d'%(task,n),train=train,test=test)

