from replicate import *
def pool_for(task):
    p=chosen(task,'random' if task=='xor' else 'de')
    a,f,d,g,b,L,m=p
    v=qmc.LatinHypercube(2,seed=1092).random(23)
    gains=np.vstack([[125.,8.],qmc.scale(v,[40.,4.],[430.,37.])])
    return [(2500.,80.,260.,x,y,L,m) for x,y in gains]

def screen(job):
    task,i=job
    rows=[]
    for j,p in enumerate(pool_for(task)):
        s=trial(2,task,i,p)
        rows.append(dict(task=task,seed=i,k=j,ga=p[3],gd=p[4],val=s['val'] if not s['status'] else 1.,status=s['status']))
    return rows

def test(job):
    task,i=job
    par=chosen(task,'random' if task=='xor' else 'de')
    raw=[dataset(task,i,j) for j in range(3)]
    Y=[r[1] for r in raw]
    rows=[]
    for key in ('learned','best_gain','disconnected','tangent','tangent_half','tangent_readout'):
        X=[];failed=False
        for j,(u,y) in enumerate(raw):
            if key=='disconnected':
                samples=[stream(1,u,par,i+700*h,j) for h in (0,1)]
                if any(s[0] for _,s in samples):failed=True;break
                q=np.concatenate([r for r,_ in samples],1)
            elif key.startswith('tangent'):
                eps=.00025 if key=='tangent_half' else .0005
                # Common thermal path; linear perturbation of the complete drive history.
                samples=[stream(2,u*w,par,i,j,sigma=0.) for w in (0,eps,-eps)]
                if any(s[0] for _,s in samples):failed=True;break
                z,hi,lo=[r for r,_ in samples]
                noise=np.random.default_rng(1800000+100*i+j).normal(size=z.shape)*.0005
                q=z+(hi-lo)/(2*eps)+noise
                if key=='tangent_readout':
                    X.append(features(z+noise)+(features(hi+noise)-features(lo+noise))/(2*eps))
                    continue
            else:
                q,s=stream(2,u,par if key=='learned' else best[task],i,j)
                if s[0]:failed=True;break
            X.append(features(q))
        te=1. if failed else loss(task,predict(fit(task,X,Y)[1],X[-1]),Y[-1])
        rows.append(dict(task=task,seed=i,model=key,failed=int(failed),test=te))
    return rows
if __name__=='__main__':
    r=jobs('gain_search',[(t,i) for t in choices for i in range(1200,1204)],screen)
    best={}
    for t in choices:
        k=min(range(24),key=lambda k:np.mean([x['val'] for x in r if x['task']==t and x['k']==k]))
        best[t]=pool_for(t)[k]
    jobs('ablate',[(t,i) for t in choices for i in range(1220,1250)],test)

