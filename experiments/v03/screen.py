from pnn03_core import *
def pilot(job):
    n,task,i=job
    cache={}
    result=[]
    for family,pars in banks().items():
        for k,par in enumerate(pars):
            if par not in cache:cache[par]=trial(n,task,i,par)
            result.append(dict(N=n,task=task,seed=i,family=family,k=k,**cache[par]))
    return result

if __name__=='__main__':
    work=[(n,t,i) for n in CFG['counts'] for t in CFG['tasks'] for i in CFG['pilot']]
    r=jobs('screen',work,pilot)
    best=[]
    for n in CFG['counts']:
        for task in CFG['tasks']:
            for family,pars in banks().items():
                def value(k):
                    z=[x for x in r if x['N']==n and x['task']==task and x['family']==family and x['k']==k]
                    return np.inf if any(x['status'] for x in z) else np.mean([x['val'] for x in z])
                k=min(range(len(pars)),key=value)
                assert np.isfinite(value(k))
                best.append(dict(N=n,task=task,family=family,k=k,val=value(k),**dict(zip('A f dc ga gd L mask'.split(),pars[k]))))
    csvout('selected',best)
