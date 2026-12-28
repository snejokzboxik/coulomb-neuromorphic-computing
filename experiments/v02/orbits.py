from motion import *
from concurrent.futures import ThreadPoolExecutor
import csv
G=load()
def evaluate(par):
    d,ne,f,A,dc,n,drag,steps=par
    P=particles(n,d,ne)
    x=initial(n,center(G,P,dc));x[0,0]+=.04
    y,s=evolve(G,P,x,drive(450,A,f,dc),f,steps,drag,samples=4)
    a=y[-400:,:,:3]
    diff=lambda a:np.sqrt(np.mean((a[4:]-a[:-4])**2))
    return [*par,*s[:6],diff(a),diff(y[400:800,:,:3]),np.sqrt(np.mean((a[8:]-a[:-8])**2))]
def write(name,pars):
    evaluate(pars[0])
    with ThreadPoolExecutor(7) as pool:rows=list(pool.map(evaluate,pars))
    with open(out/(name+'.csv'),'w',newline='') as f:
        w=csv.writer(f);w.writerow('d ne Hz V DC N drag steps status cycles min_mm max_speed radius zmin dT early_dT d2T'.split());w.writerows(rows)
    hits=[r for r in rows if r[-1]<1e-4 and r[-3]>.01]
    print(len(rows),len(hits),hits[:2],flush=True)
    return hits
with open(out/'edges.csv') as f:cases=[r for r in csv.DictReader(f) if r['regime']=='2T']
p=[(40,80000,float(r['Hz']),float(r['peak_V']),260,int(r['N']),1,128) for r in cases]
for d,ne in [(40,80000),(30,33750),(25,19531),(35,53594)]:
    for f in [40,50,60]:
        # instability estimate based on single-coordinate monodromy
        P=particles(1,d,ne)
        z=center(G,P,260)
        for A in np.arange(1350,4001,10):
            M=np.eye(2)
            for j in range(100):
                h=1/f/100
                M[1]-=h*((.142*A*P[0,1]/P[0,0]*1e6*cos(2*pi*j/100)-3300)*M[0]+P[0,3]*M[1])
                M[0]+=h*M[1]
            if np.trace(M)<-1-np.linalg.det(M):
                p.extend([(d,ne,f,float(A+v),260,1,1,64) for v in range(-90,201,5) if A+v<=4000])
                break
hits=write('orbits',p)
if hits:
    selected=hits[::max(1,len(hits)//15)]
    write('orbit_steps',[tuple(r[:6])+ (dr,s) for r in selected for dr in [0,1,2,3] for s in [64,128,256]])

