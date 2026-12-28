from model import *
from sklearn.metrics import balanced_accuracy_score,f1_score
from sklearn.linear_model import LogisticRegression
from scipy.stats import binomtest
import csv
seednum()
rng=np.random.default_rng(108)
rows=[];stress=[]
def metrics(y,b):
 n=len(y);h=int((y==b).sum());ci=binomtest(h,n).proportion_ci()
 return [h/n,ci.low,ci.high,balanced_accuracy_score(y,b),f1_score(y,b,labels=[1],average="macro",zero_division=0)]
def save(name,header,rows):
 with open('data/'+name+'.csv','w',newline='') as file:
  writer=csv.writer(file);writer.writerow(header.split());writer.writerows(rows)
for task in ['xor','rings','and','or','moons']:
 X,y=dataset(task,512,12);V,t=dataset(task,256,23);T,b=dataset(task,1000,34)
 candidates=[]
 for method in ['L-BFGS-B','Powell']:
  p,tr=fit(X,y,method);np.savetxt('raw/'+task+method+'.txt',tr)
  candidates.append((np.logaddexp(0,(2*t-1)*(eq(V,p)[:,2]-cut)*120).mean(),method,p))
 _,method,p=min(candidates,key=lambda x:x[0])
 print(task,method,p,flush=True)
 def score(key,z):rows.append([task,key,*p,*metrics(b,z)])
 o=run(T,*p,base(len(T)))
 z=eq(T,p)[:,2];un=run(T,*init,base(len(T)))[:,0]
 np.savez('raw/'+task,X=X,y=y,V=V,t=t,T=T,b=b,o=o,p=p,z=z,un=un)
 score('RF',o[:,0]<cut);score('pseudo',z<cut);score('fixedRF',un<cut)
 score('constant',np.full_like(b,y.mean()>.5))
 def read(fun):
  return LogisticRegression(C=1000).fit(fun(X),y).predict(fun(T))
 score('linear',read(lambda x:x))
 score('readout',read(lambda x:eq(x,init)[:,2:]*100))
 score('quadratic',read(lambda x:(x*x).sum(1,keepdims=True) if task=='rings' else x.prod(1,keepdims=True)))
 score('tanh2',read(lambda x:(np.tanh(5*(x.sum(1)+1))-np.tanh(5*(x.sum(1)-1)))[:,None]))
 # single Duffing mode (dimensionless static solution u+u^3=x1+x2)
 score('duffing',read(lambda x:2/np.sqrt(3)*np.sinh(np.arcsinh(1.5*np.sqrt(3)*x.sum(1,keepdims=True))/3)))
 if task not in ['xor','rings']:continue
 n=400
 def test(name,v,z):
  stress.append([task,name,v,np.isnan(z).mean(),*metrics(b[:n],np.where(np.isfinite(z),z<cut,-1))])
  np.save('raw/%s_%s_%s'%(task,name,v),z)
 for s in [.1,.5,1,5,10]:test('camera_um',s,o[:n,0]+rng.normal(size=n)*s*1e-6*np.sqrt(2)/L)
 for name,ix,vals in [('diam',slice(0,2),[.01,.05,.1,.2]),('charge',slice(2,4),[.01,.05,.1,.2]),('RF',4,[.001,.01,.05]),('defect',5,[.01,.05]),('flow',6,[.001,.01]),('vis',7,[.02,.1]),('phase',8,[3.14]),('initial',9,[.1]),('SN',10,[1]),('thermal',11,[296]),('drift',slice(2,4),[-.01,-.05])]:
  for s in vals:
   P=base(n);P[:,ix]+=s*(1 if name in ['SN','thermal','drift','vis','flow'] else np.clip(rng.normal(size=P[:,ix].shape),-3,3))
   test(name,s,run(T[:n],*p,P)[:,0]);np.save('raw/P_%s_%s_%s'%(task,name,s),P)
save('bench','task model a c acc low high BA F1',rows)
save('stress','task perturb level lost acc low high BA F1',stress)


