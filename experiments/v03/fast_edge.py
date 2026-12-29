"""Numerical sensitivity of filtered envelopes, frozen readout."""
from replicate import *
def run(job):
    task,i=job
    par=chosen(task,'random' if task=='xor' else 'de')
    data=[dataset(task,i,j) for j in range(3)]
    X=[];Y=[]
    for j,(u,y) in enumerate(data[:2]):
        q,s=stream(2,u,par,i,j)
        assert not s[0]
        X.append(features(q));Y.append(y)
    w=fit(task,X,Y)[1]
    rows=[]
    u,y=data[2]
    for h in (48,192,768):
        for tau in (0,.1,.5):
            q,s=stream(2,u,par,i,2,variant='tau' if tau else '',factor=tau,steps=h)
            rows.append(dict(task=task,seed=i,steps=h,tau=tau,status=int(s[0]),
                             error=1. if s[0] else loss(task,predict(w,features(q)),y)))
    return rows
if __name__=='__main__':jobs('fast_edge',[(t,i) for t in choices for i in range(1800,1805)],run)
