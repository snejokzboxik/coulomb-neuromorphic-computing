from phase import *
import csv
def one(a):
    key,steps,t,k,extra,temp,seed=a
    g,y=states[key,steps]
    base=read(y[-2:]);v=base[0]-base[1]
    S=drive(k+200,A,f)
    mult=1+extra/k
    S[:k,1]*=mult;S[:k,0]*=mult**1.7
    z,s=evolve(g,P,y[-2+t],S,f,steps,temp=temp,seed=seed,samples=2)
    w=read(z[1::2]);d=(w[-20::2]-w[-19::2]).mean(0)*(-1)**(t+1)
    return a+[*s[:6],d@v/(v@v),np.linalg.norm(d+v)/np.linalg.norm(v)],w
states={}
for key in ['nominal','fine','offset']:
    g=load(key)
    for steps in [64,128,256]:
        y,s=steady(g,steps=steps)
        states[key,steps]=g,y
params=[[k,h,t,r,j,0.,0] for k,h in states for t in [0,1] for r in [20,60,160] for j in [0,1]]
params.extend([['nominal',128,t,60,j,296.,s] for t in [0,1] for j in [0,1] for s in range(20)])
with ThreadPoolExecutor(7) as pool:R=list(pool.map(one,params))
with open(out/'slip.csv','w',newline='') as fp:
    w=csv.writer(fp);w.writerow('geometry steps bit duration extra temperature seed status cycles min_mm speed radius zmin projection mismatch'.split());w.writerows(p for p,y in R)
np.savez_compressed(out/'slip.npz',**{str(i):y for i,(p,y) in enumerate(R)})

