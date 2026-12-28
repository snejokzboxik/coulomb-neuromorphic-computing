from replicate import *
from scipy.integrate import solve_ivp
from scipy.optimize import linear_sum_assignment

def experiment(task):
    par=chosen(task,'random' if task=='xor' else 'de')
    a,f,d,g,b,L,m=par
    p=particles(2)
    x=initial(2,center(G,p,d),133)
    start=evolve(G,p,x,drive(200,a,f,d),f,192)[0][-1]
    U,Y=dataset(task,970,2,8)
    A,D=command(U,par)
    S=drive(A.size,a,f,d)
    S[:,0]=A.ravel();S[:,2]=D.ravel()
    mass,Q,diam,gamma=p[0]
    def rhs(t,X):
        z=X.reshape(2,6);r=z[:,:3];v=z[:,3:]
        rf=amp*np.cos(2*np.pi*t*f)
        cmd=np.array([rf,-rf,rf,-rf,dc])
        if np.any((r[:,2]<.4)|(r[:,2]>6.1)) or np.max(np.linalg.norm(r[:,:2],axis=1))>2.5:raise ValueError('outside map')
        F=np.array([field(*q,cmd,G) for q in r])*1e6*Q/mass
        F[:,2]-=9810.
        sep=r[0]-r[1]
        assert np.linalg.norm(sep)>.04
        F+=np.array([sep,-sep])*1e9*K*Q**2/mass/np.linalg.norm(sep)**3
        Re=1.2*diam*np.linalg.norm(v,axis=1)*.001/1.82e-5
        F-=gamma*(1+.15*Re[:,None]**.687)*v
        return np.column_stack([v,F]).ravel()
    state=start.ravel()
    path=[]
    for amp,_,dc,*_ in S:
        result=solve_ivp(rhs,[0,1/f],state,method='DOP853',rtol=2e-10,atol=1e-11,max_step=1/(16*f))
        assert result.success
        state=result.y[:,-1]
        path.append(state.reshape(2,6))
    path=np.array(path)
    np.savez_compressed(OUT/f'check_{task}.npz',initial=start,U=U,Y=Y,S=S,dop=path)
    rows=[]
    for h in (24,48,96,192,384):
        y,s=evolve(G,p,start,S,f,h)
        err=y-path
        assert not s[0]
        rows.append(dict(task=task,h=h,rms_um=np.mean(err[:,:,:3]**2)**.5*1000,
                         worst_um=np.max(abs(err[:,:,:3]))*1000,rms_v=np.mean(err[:,:,3:]**2)**.5))
    return rows

def reset(job):
    task,i=job
    par=chosen(task,'random' if task=='xor' else 'de')
    a,f,d,g,b,L,m=par
    p=particles(2)
    x=initial(2,center(G,p,d),i)
    U,Y=dataset(task,i,2,2)
    def sequence(u):
        s=drive(140+L+64,a,f,d)
        A,D=command(u[None],par)
        s[140:140+L,0]=A[0];s[140:140+L,2]=D[0]
        return evolve(G,p,x,s,f,96,temp=296.,seed=800+i)
    first,st=sequence(U[0]);second,s=sequence(U[1])
    assert not st[0] and not s[0]
    rows=[]
    for k in (0,1,2,3,5,8,12,20,32,64):
        dif=first[139+L+k]-second[139+L+k]
        rows.append(dict(task=task,seed=i,cycles=k,ms=1000*k/f,
                         pos_um=1000*np.max(np.linalg.norm(dif[:,:3],axis=1)),
                         vel_mms=np.max(np.linalg.norm(dif[:,3:],axis=1))))
    return rows

def lyap(job):
    task,i,driven=job
    par=chosen(task,'random' if task=='xor' else 'de')
    a,f,d,g,b,L,m=par
    p=particles(2)
    x=initial(2,center(G,p,d),i)
    x=evolve(G,p,x,drive(180,a,f,d),f,96)[0][-1]
    q,_=dataset(task,i,1,80)
    A,D=command(q,par)
    S=drive(A.size,a,f,d)
    if driven:S[:,0]=A.ravel();S[:,2]=D.ravel()
    scale=np.array([1.,1.,1.,2*np.pi*f,2*np.pi*f,2*np.pi*f])
    dx=np.random.default_rng(i).normal(size=x.shape)
    eps=1e-7;dx*=eps/np.linalg.norm(dx)
    logs=[]
    for z in S.reshape(-1,L,7):
        u,s=evolve(G,p,x,z,f,96)
        v,r=evolve(G,p,x+dx*scale,z,f,96)
        assert not s[0] and not r[0]
        x=u[-1]
        dx=(v[-1]-x)/scale
        length=np.linalg.norm(dx)
        logs.append(np.log(length/eps))
        dx*=eps/length
    return [dict(task=task,seed=i,driven=driven,per_s=np.mean(logs[10:])*f/L)]
if __name__=='__main__':
    jobs('dop',list(choices),experiment)
    jobs('reset',[(t,i) for t in choices for i in range(930,960)],reset)
    jobs('lyap',[(t,i,k) for t in choices for i in range(930,950) for k in [0,1]],lyap)

