"""Calibrate the physical pair once per device. Compare terminal and trajectory readout."""
from replicate import *
def run(job):
    i,task,kind,factor=job
    par=chosen(task,'random' if task=='xor' else 'de')
    F=[];Y=[]
    for j in range(3):
        u,y=dataset(task,i,j)
        q,s=stream(2,u,par,i,j,raw=True,variant=kind,factor=factor,device=3700000+i)
        if s[0]:break
        z=q[:,:,-1,:,:3]+np.random.default_rng(390000+100*i+j).normal(size=q[:,:,-1,:,:3].shape)*.0005
        H=features(z.reshape(-1,2,3)).reshape(len(y),-1,6)
        # Observe only the last three periods irrespective of presentation length.
        F.append(dict(end=H[:,-1],trajectory=H[:,-3:].reshape(len(y),18),
                      height=H[:,-3:,:][:,:,[2,5]].reshape(len(y),6)))
        Y.append(y)
    rows=[]
    for key in ('end','trajectory','height'):
        if s[0]:err=1.
        else:
            X=[z[key] for z in F]
            err=loss(task,predict(fit(task,X,Y)[1],X[2]),Y[2])
        rows.append(dict(task=task,seed=i,kind=kind,level=factor,readout=key,status=int(s[0]),test=err))
    return rows
if __name__=='__main__':
    jobs('adapt',[(i,t,k,v) for i in range(1400,1430) for t in choices for k,v in
                  [('charge',0),('charge',.01),('charge',.02),('charge',.05),('diam',.01),('diam',.02),('diam',.05)]],run)
