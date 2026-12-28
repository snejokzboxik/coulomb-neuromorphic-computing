"""Discrete adjoint and two-resolution training diagnostic on an uninterrupted XOR sequence."""
from replicate import *
p=particles(2)
scale=np.tile([1.,1.,1.,500.,500.,500.],(2,1))
ref=chosen('xor','random')
a,f,d,g,b,L,m=ref
x0=evolve(G,p,initial(2,center(G,p,d),13),drive(150,a,f,d),f,96)[0][-1]/scale
def step(x,v,cmd,h):
    A,D=cmd
    S=drive(1,A+50*v[0],f,D+5*v[1])
    z,s=evolve(G,p,x*scale,S,f,h)
    if s[0]:raise RuntimeError('domain failure')
    return z[-1]/scale

def objective(v,i,h=96,reverse=0):
    u,y=dataset('xor',i,0,6)
    U,D=command(u,ref)
    seq=list(zip(U.flat,D.flat))
    path=[x0];grad=[];J=0.
    for j,cmd in enumerate(seq):
        x=step(path[-1],v,cmd,h)
        path.append(x)
        grad.append(np.zeros_like(x))
        if (j+1)%L==0:
            # Fixed bounded-scale target for transverse squared separation, no fitted labels.
            delta=x[1,:2]-x[0,:2]
            e=delta@delta/.04-(.6+.3*y[j//L])
            J+=.5*e**2/len(y)
            grad[-1][1,:2]=2*delta*e/(.04*len(y))
            grad[-1][0,:2]=-grad[-1][1,:2]
    if not reverse:return J
    adj=np.zeros_like(x0)
    dv=np.zeros(2)
    for x,cmd,dj in reversed(list(zip(path[:-1],seq,grad))):
        adj+=dj
        def proj(X,V):return np.sum(adj*step(X,V,cmd,reverse))
        for j,vj in enumerate(np.eye(2)*1.e-5):
            dv[j]+=(proj(x,v+vj)-proj(x,v-vj))/2.e-5
        adj=np.array([(proj(x+dx,v)-proj(x-dx,v))/2.e-7
                      for dx in np.eye(12).reshape(12,2,6)*1.e-7]).reshape(2,6)
    return J,dv
def check(i):
    r=[]
    for reverse in (96,32):
        v=np.zeros(2)
        for j in range(4):
            obj,g=objective(v,i,96,reverse)
            fd=np.array([(objective(v+dv,i)-objective(v-dv,i))/2e-4 for dv in np.eye(2)*1e-4])
            r.append(dict(seed=i,backward_steps=reverse,iteration=j,A_shift_V=v[0]*50,
                DC_shift_V=v[1]*5,loss=obj,grad_A=g[0],grad_DC=g[1],fd_A=fd[0],fd_DC=fd[1],
                relative=np.linalg.norm(fd-g)/max(np.linalg.norm(fd),1e-10)))
            v=np.clip(v-.15*g/max(.01,np.linalg.norm(g)),-1,1)
    return r
if __name__=='__main__':
    jobs('adjoint',list(range(1100,1108)),check)

