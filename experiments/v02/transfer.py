from memory import *
from summary import write
from scipy.optimize import linear_sum_assignment
def run(par):
    n,seed,init,noise,thermal=par
    seq=aligned(seed);Y=[targets(u) for u in seq]
    F=[];saves=[]
    for j,u in enumerate(seq):
        ic=seed*100+(j if init=='new' else 0)
        y,s=response(G,particles(n),np.r_[np.zeros(200),u],mode='both',steps=64,noise=thermal,seed=ic,thermal_seed=300000+100*seed+j)
        if s[0]:return [par+['reject',s[0]]+[np.nan]*7]
        q=y[:,:,:3]+np.random.default_rng(15000+100*seed+j).normal(size=y[:,:,:3].shape)*noise*.001
        ref=q[160:200].mean(0)
        if not j:master=ref
        _,ix=linear_sum_assignment(np.linalg.norm(master[:,None,:]-ref[None,:,:],axis=2))
        i,k=np.triu_indices(n,1)
        D=np.linalg.norm(q[:,i]-q[:,k],axis=2)
        C=q.reshape(len(q),-1)
        R=(q[:,ix]-ref[ix]).reshape(len(q),-1)
        Z=np.sort(D,axis=1)
        x=q-q.mean(1,keepdims=True)
        B=np.c_[q.mean(1),np.linalg.eigvalsh(x.transpose(0,2,1)@x),np.stack([np.exp(-((D-r)/.045)**2).mean(1) for r in np.linspace(.12,.95,18)],1)]
        feats=dict(labels=C,match_center=R,sorted=Z,shape=B,centered=B-B[160:200].mean(0))
        F.append({name:z[300:] for name,z in feats.items()})
        if seed==101:saves.append(q)
    if saves:np.savez_compressed(out/f'example_{n}_{init}_{noise}_{thermal}.npz',**{str(i):a for i,a in enumerate(saves)})
    return [par+[key,0,*score(predict([z[key] for z in F],Y,24)[0],Y[-1])[:7]] for key in F[0]]
jobs=[[8,i,k,s,t] for i in range(101,121) for k in ['same','new'] for s,t in [(0,0),(.5,296)]]
with ThreadPoolExecutor(6) as pool:res=list(pool.map(run,jobs))
write('transfer','N seed init sigma temp readout status MC IPC2 XOR parity N2 N5 N10'.split(),sum(res,[]))
if __name__=='__main__':
    from summary import read
    r=read('transfer')
    rows=[]
    for temp in ['0','296']:
        for init in ['new','same']:
            for k in ['shape','match_center','sorted','centered']:
                def vec(tag):return np.array([float(i['MC']) for i in r if i['init']==init and i['temp']==temp and i['readout']==tag])
                d=vec(k)-vec('labels')
                ci=np.percentile(np.random.default_rng(71).choice(d,(20000,len(d))).mean(1),[2.5,97.5])
                rows.append([temp,init,k,len(d),d.mean(),*ci])
    write('paired','temp init readout seeds gain low high'.split(),rows)

