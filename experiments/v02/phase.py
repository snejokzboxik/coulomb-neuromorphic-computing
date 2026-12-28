from responses import *
from concurrent.futures import ThreadPoolExecutor
import csv
n=8;A=2343.75;f=55.
P=particles(n);G=load()
def steady(g,A=A,steps=128,seed=13):
    x=initial(n,center(g,P,260.),seed);x[0,0]+=.04
    return evolve(g,P,x,drive(450,A,f),f,steps)
def read(y):
    x=y[:,:,:3];x=x-x.mean(1)[:,None,:]
    return np.stack([np.mean(x[:,:,i]*x[:,:,j],axis=1) for i,j in [(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]],1)
def pulse(args):
    mode,h,delay,t0,steps,key,seed,noise=args
    g,base=states[key,steps]
    ref=read(base[-2:]);v=ref[0]-ref[1]
    start=base[-2+t0]
    S=drive(200,A,f)
    S[0,mode]+=h
    if mode==3:S[0,0]=A;S[0,3]=h
    if delay:S[delay,mode]+=h
    y,s=evolve(g,P,start,S,f,steps,temp=noise,seed=seed)
    if s[0]:return args+[*s[:5],np.nan,np.nan,np.nan,np.nan],y
    q=read(y);diff=(q[-2]-q[-1])*(-1)**(t0+1)
    proj=diff@v/(v@v)
    mismatch=np.linalg.norm(diff+v)/np.linalg.norm(v)
    err=np.max(abs(y[-1]-y[-3]))
    return args+[*s[:5],proj,mismatch,err,np.max(abs(y[:30,:,:3]-start[:,:3]))],y
def write(key,pars):
    with ThreadPoolExecutor(6) as pool:r=list(pool.map(pulse,pars))
    with open(out/(key+'.csv'),'w',newline='') as fp:
        w=csv.writer(fp);w.writerow('channel kick delay start steps geometry seed temp status cycles min_mm speed rmax projection mismatch residual max_deflection'.split());w.writerows(i for i,y in r)
    return r
if __name__=='__main__':
    states={}
    for key in ['nominal','fine','offset']:
        g=load(key)
        for steps in [64,128,256]:
            z,s=steady(g,steps=steps)
            assert not s[0]
            states[key,steps]=(g,z)
    print(read(states['nominal',128][1][-2:]))
    pars=[[k,float(h),delay,t,128,'nominal',0,0.] for k,hs in [(0,np.arange(-600,801,50)),(2,np.arange(-80,41,10)),(3,np.arange(-40,41,5))] for h in hs for t in [0,1] for delay in [0,2,5]]
    r=write('phase',pars)
    ok=[(p,y) for p,y in r if p[2]==0 and p[-3]<.05 and p[1]!=0]
    print('single reversals',len(ok),flush=True)
    if ok:
        selected=[]
        for k in [0,2,3]:
            cand=[(p,y) for p,y in ok if p[0]==k]
            if not cand:continue
            p,y=min(cand,key=lambda xy:abs(xy[0][1]))
            print(p,flush=True)
            np.savez_compressed(out/f'flip{k}.npz',y=y,parameters=np.array(p[:4]))
            selected.extend([[k,p[1],0,t,step,key,seed,T] for t in [0,1] for step in [64,128,256] for key in ['nominal','fine','offset'] for T in [0.,296.] for seed in range(3 if T else 1)])
        write('phase_check',selected)
    pars=[(a,seed) for a in np.arange(2180,2481,10) for seed in range(3)]
    def band(p):
        a,seed=p;z,s=steady(G,a,64,seed)
        return [a,seed,s[0],np.sqrt(np.mean((z[-50:,:,:3]-z[-51:-1,:,:3])**2)),np.sqrt(np.mean((z[-50:,:,:3]-z[-52:-2,:,:3])**2))]
    with ThreadPoolExecutor(7) as pool:np.savetxt(out/'band.txt',list(pool.map(band,pars)))


