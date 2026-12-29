from pnn03_core import *
# Two pilot-derived hypotheses, fixed before analysis of confirmation.
choices={'xor':banks()['joint'][4],'rings':banks()['joint'][1]}
def record(task,i,par,A,change,level,**kw):
    X,Y,model=A
    u,y=dataset(task,i,2)
    q,s=stream(2,u,par,i,2,**kw)
    row=dict(task=task,seed=i,change=change,level=level,status=int(s[0]),sep=s[2],radius=s[4])
    if q is None:return dict(row,error=1.)
    return dict(row,error=loss(task,predict(model,features(q)),y))

def stress(job):
    task,i=job
    par=choices[task]
    X=[];Y=[]
    for j in (0,1):
        u,y=dataset(task,i,j)
        q,s=stream(2,u,par,i,j)
        if q is None:raise RuntimeError('calibration failed')
        X.append(features(q));Y.append(y)
    _,model=fit(task,X,Y)
    def test(k,t,**kw):return record(task,i,par,(X,Y,model),k,t,**kw)
    rows=[test('reference',0)]
    for name,levels in [('charge',[.0025,.005,.01,.02,.05,.1]),('diam',[.0025,.005,.01,.02,.05,.1]),
                        ('tau',[.1,.25,.5,1,2,5]),('phase',[.01,.05]),('freq',[.001,.01]),
                        ('jitter',[.001,.01]),('dc_lag',[1]),('lag',[1])]:
        for v in levels:rows.append(test(name,v,variant=name,factor=v))
    for v in [0,2,3]:rows.append(test('drag',v,drag=v))
    for v in [.5,.8,1.2]:rows.append(test('coupling',v,coupling=v))
    u,y=dataset(task,i,2)
    q,s=stream(2,u,par,i,2,raw=True)
    assert not s[0]
    q=q[:,-1,:,:,:3]
    noise=np.random.default_rng(1800000+100*i+2).normal(size=q[:,-1].shape)
    z=q[:,-1]+noise*.0005
    def sensor(k,l,z):
        err=loss(task,predict(model,features(z)),y)
        rows.append(dict(task=task,seed=i,change=k,level=l,status=0,sep=s[2],radius=s[4],error=err))
    for v in [.1,.5,1,2,5,10]:
        sensor('camera',v,q[:,-1]+noise*.001*v)
    for v in [2,4]:
        sensor('blur_quarters',v,q[:,-v:].mean(1)+noise*.0005)
    sensor('early_quarter',1,q[:,-2]+noise*.0005)
    sensor('swap',1,z[:,::-1])
    for v in [.01,.05,.1]:
        obs=z.copy()
        for k in np.flatnonzero(np.random.default_rng(8300+i).random(len(y))<v):
            if k:obs[k]=obs[k-1]
        sensor('miss',v,obs)
    for k,ids in [('xz',[0,2,3,5]),('xy',[0,1,3,4]),('center',[0,1,2]),('variance',[3,4,5])]:
        no=[x for x in range(6) if x not in ids]
        F=features(z)
        F[:,no]=model[0][no]
        sensor_error=loss(task,predict(model,F),y)
        rows.append(dict(task=task,seed=i,change=k+'_frozen',level=0,status=0,sep=s[2],radius=s[4],error=sensor_error))
        _,w=fit(task,[a[:,ids] for a in X],Y)
        rows.append(dict(task=task,seed=i,change=k+'_fit',level=0,status=0,sep=s[2],radius=s[4],
                         error=loss(task,predict(w,F[:,ids]),y)))
    return rows

def protocols(job):
    task,i=job
    par=choices[task]
    a,f,d,g,b,L,m=par
    variants={'reference':par,'no_mask':(a,f,d,g,b,L,0),
              'base_field':(2500,80,260,g,b,L,m),'base_gain':(a,f,d,125,8,L,m),
              'matched_gain':(2500,80,260,g,b,6,0),'same_cycles':(2500,80,260,g,b,L,0)}
    rows=[]
    for key,value in variants.items():
        rows.append(dict(task=task,seed=i,change=key,level=0,**trial(2,task,i,value,final=True)))
    for key,levels in [('steps',[96,192]),('wash',[1,3,8,20]),('coupling',[.5,.8,1.2]),('drag',[0,2])]:
        for v in levels:
            rows.append(dict(task=task,seed=i,change=key,level=v,**trial(2,task,i,par,final=True,**{key:v})))
    return rows
if __name__=='__main__':
    work=[(t,i) for i in range(300,320) for t in choices]
    for key in sys.argv[1:]:jobs('tests' if key=='protocols' else key,work,globals()[key])
