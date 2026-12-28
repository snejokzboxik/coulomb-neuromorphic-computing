from probe import *
def run(job):
    task,i=job
    par=choices[task]
    raw=[dataset(task,i,j) for j in range(3)]
    Y=[y for u,y in raw]
    rows=[]
    def get(j,kind,amount):
        u=raw[j][0]
        z,s=stream(2,u,par,i,j,variant=kind,factor=amount,device=3700000+i)
        return None if s[0] else features(z)
    X=[get(j,'',0) for j in range(3)]
    _,w=fit(task,X,Y)
    for kind in ('charge','diam'):
        for amount in (0,.0025,.005,.01,.02,.05,.1):
            Z=[get(j,kind,amount) for j in range(3)]
            fail=any(z is None for z in Z)
            def err(q,m):return loss(task,predict(m,q),Y[2])
            if not fail:
                refit=fit(task,Z,Y)[1]
                # Estimate device bias only with 32 paired calibration inputs.
                offset=(Z[0][:32]-X[0][:32]).mean(0)
                scores=[err(Z[2],w),err(Z[2]-offset,w),err(Z[2],refit)]
            else:scores=[1.]*3
            rows.append(dict(task=task,seed=i,kind=kind,amount=amount,failed=int(fail),
                             frozen=scores[0],offset=scores[1],refit=scores[2]))
    return rows

def multi(job):
    task,i=job
    par=choices.get(task,banks()['joint'][4])
    rows=[]
    raw=[dataset(task,i,j) for j in range(3)]
    Y=[y for u,y in raw]
    for key,config in [('joint',par),('gain',banks()['gain'][5 if task=='xor' else 3]),('separate',par)]:
        F=[];failed=False
        for j,(u,y) in enumerate(raw):
            if key=='separate':
                trials=[stream(1,u,config,i+10000*h,j,raw=True) for h in (0,1)]
                if any(t[1][0] for t in trials):failed=True;break
                z=np.concatenate([t[0] for t in trials],axis=3)
            else:
                z,s=stream(2,u,config,i,j,raw=True)
                if s[0]:failed=True;break
            z=z[:,:,:,:,:3]
            z+=np.random.default_rng(670000+100*i+j).normal(size=z.shape)*.0005
            c=z.mean(3)
            H=np.concatenate([c,((z-c[:,:,:,None,:])**2).mean(3)],axis=-1)
            def flat(a):return a.reshape(len(u),-1)
            F.append(dict(end=H[:,-1,-1],three=flat(H[:,-3:,-1]),six_z=flat(H[:,-3:,-1][:,:,[2,5]]),
                          two_frames=flat(H[:,-3:,1::2]),four_frames=flat(H[:,-3:])))
        for name,cols in [('end',6),('three',18),('six_z',6),('two_frames',36),('four_frames',72)]:
            if failed:te=1.
            else:
                X=[f[name] for f in F]
                w=fit(task,X,Y)[1]
                te=loss(task,predict(w,X[2]),Y[2])
            rows.append(dict(task=task,seed=i,setup=key,readout=name,columns=cols,failed=int(failed),test=te))
    return rows
if __name__=='__main__':
    jobs('calibrate',[(t,i) for t in choices for i in range(600,620)],run)
    jobs('multi',[(t,i) for t in [*choices,'regression','spirals'] for i in range(600,630)],multi)

